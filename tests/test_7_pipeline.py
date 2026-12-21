"""7. Весь пайплайн одним тестом — через ту же функцию run_pipeline, что и обычный запуск."""

import pytest

from attrition.__main__ import main
from attrition.pipeline import run_pipeline


def test_full_pipeline_on_small_valid_file(valid_csv):
    result = run_pipeline(valid_csv)

    # прогноз есть для каждого объекта тестовой выборки, и только для них
    assert len(result["predictions"]) == len(result["y_test"]) == 20
    assert result["predictions"].index.equals(result["y_test"].index)
    assert set(result["predictions"].unique()) <= {0, 1}

    # основная метрика (F1) и остальные рассчитаны и лежат в [0, 1]
    for name in ["f1", "recall", "precision", "accuracy"]:
        assert 0.0 <= result["metrics"][name] <= 1.0
    assert isinstance(result["meets_passport"], bool)


def test_full_pipeline_reproduces_pr4_result(full_dataset):
    """На полном датасете пайплайн повторяет результат лучшей модели из ПР4 на тесте."""
    metrics = run_pipeline(full_dataset)["metrics"]
    assert metrics["f1"] == pytest.approx(0.500, abs=0.001)
    assert metrics["recall"] == pytest.approx(32 / 47)
    assert metrics["precision"] == pytest.approx(0.395, abs=0.001)


def test_command_line_run(valid_csv, capsys):
    assert main([str(valid_csv)]) == 0
    assert "f1" in capsys.readouterr().out


def test_command_line_reports_errors(tmp_path, bad_target_csv, capsys):
    assert main([str(tmp_path / "missing.csv")]) == 1
    assert "не найден" in capsys.readouterr().err
    assert main([str(bad_target_csv)]) == 1
    assert "Attrition" in capsys.readouterr().err
