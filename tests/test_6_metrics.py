"""6. Вычисление метрик на примерах, которые можно посчитать вручную."""

import pytest

from attrition.metrics import compute_metrics, meets_passport


def test_accuracy_hand_example():
    # факт [0, 1, 1, 0], прогноз [0, 1, 0, 0]: верно 3 из 4 -> 0,75
    assert compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])["accuracy"] == pytest.approx(0.75)


def test_precision_recall_f1_hand_example():
    # TP = 1 (2-й объект), FN = 1 (3-й), FP = 0
    # precision = 1 / (1 + 0) = 1; recall = 1 / (1 + 1) = 0,5; F1 = 2*1*0,5 / 1,5 = 2/3
    m = compute_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 / 3)


def test_metrics_with_false_alarms():
    # факт [1, 1, 0, 0, 0], прогноз [1, 0, 1, 1, 0]: TP = 1, FN = 1, FP = 2, TN = 1
    m = compute_metrics([1, 1, 0, 0, 0], [1, 0, 1, 1, 0])
    assert m["accuracy"] == pytest.approx(2 / 5)
    assert m["precision"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(1 / 2)
    assert m["f1"] == pytest.approx(0.4)


def test_no_positive_predictions_gives_zero_not_error():
    # модель «всегда остаётся» (baseline из ПР4): accuracy 0,75, но recall и F1 = 0
    m = compute_metrics([0, 0, 0, 1], [0, 0, 0, 0])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["recall"] == 0 and m["f1"] == 0


@pytest.mark.parametrize("recall, precision, expected", [
    (0.73, 0.39, True),     # кросс-валидация из ПР4
    (0.68, 0.40, False),    # тест из ПР4: recall ниже 0,70
    (0.90, 0.20, False),    # recall высокий, но слишком много ложных тревог
])
def test_passport_criterion(recall, precision, expected):
    assert meets_passport({"recall": recall, "precision": precision}) is expected
