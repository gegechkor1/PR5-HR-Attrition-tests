"""3. Предобработка: шаги с заранее известным результатом."""

import numpy as np
import pandas as pd
import pytest

from attrition.data import clean_data, load_data, split_features_target
from attrition.preprocessing import (binary_encoder, build_preprocessor, log_transformer,
                                     nominal_encoder, numeric_imputer, travel_encoder)


def test_median_imputer_uses_train_median():
    """Обучающие значения 2, 4, 6 -> медиана 4; пропуск в проверочной строке заменяется на 4."""
    train = pd.DataFrame({"NumCompaniesWorked": [2.0, 4.0, 6.0]})
    check = pd.DataFrame({"NumCompaniesWorked": [np.nan, 9.0]})
    imputer = numeric_imputer().fit(train)
    result = imputer.transform(check)
    assert result[0, 0] == 4.0
    assert result[1, 0] == 9.0          # непустое значение не меняется


def test_median_imputer_ignores_check_data():
    """Медиана берётся только из обучающих данных, а не из проверочных (нет утечки)."""
    train = pd.DataFrame({"x": [2.0, 4.0, 6.0]})
    check = pd.DataFrame({"x": [np.nan, 100.0, 100.0, 100.0]})
    assert numeric_imputer().fit(train).transform(check)[0, 0] == 4.0


def test_travel_encoder_keeps_order():
    """Non-Travel -> 0, Travel_Rarely -> 0.5, Travel_Frequently -> 1."""
    data = pd.DataFrame({"BusinessTravel": ["Travel_Frequently", "Non-Travel", "Travel_Rarely"]})
    result = travel_encoder().fit_transform(data).ravel()
    assert result.tolist() == [1.0, 0.0, 0.5]


def test_nominal_one_hot_encoding():
    train = pd.DataFrame({"MaritalStatus": ["Single", "Married", "Divorced"]})
    encoder = nominal_encoder().fit(train)
    assert list(encoder.get_feature_names_out()) == [
        "MaritalStatus_Divorced", "MaritalStatus_Married", "MaritalStatus_Single"]
    assert encoder.transform(pd.DataFrame({"MaritalStatus": ["Married"]})).toarray().tolist() == [[0, 1, 0]]


def test_binary_encoder_gives_one_column():
    train = pd.DataFrame({"OverTime": ["No", "Yes", "No"]})
    encoder = binary_encoder().fit(train)
    assert list(encoder.get_feature_names_out()) == ["OverTime_Yes"]
    assert encoder.transform(train).toarray().ravel().tolist() == [0, 1, 0]


def test_log_transformer():
    result = log_transformer().fit_transform(pd.DataFrame({"x": [0.0, np.e - 1]}))
    assert result["x"].tolist() == pytest.approx([0.0, 1.0])


def test_clean_data_marks_impossible_num_companies(monkeypatch):
    """0 компаний невозможно (текущая уже есть); 1 компания при стаже до неё — противоречие."""
    df = pd.DataFrame({
        "NumCompaniesWorked": [0, 1, 1, 3],
        "TotalWorkingYears":  [5, 4, 6, 10],
        "YearsAtCompany":     [3, 4, 2, 5],
    })
    from attrition import data
    monkeypatch.setattr(data, "NUMERIC_FEATURES", list(df.columns))   # фрагмент только из 3 столбцов
    cleaned = clean_data(df)
    assert cleaned["NumCompaniesWorked"].isna().tolist() == [True, False, True, False]


def test_full_preprocessor_output(valid_csv):
    """Весь ColumnTransformer: нет пропусков, train стандартизован, число признаков известно."""
    X, _ = split_features_target(clean_data(load_data(valid_csv)))
    prep = build_preprocessor(X)
    result = prep.fit_transform(X)
    assert not np.isnan(result).any()
    assert result.shape[0] == len(X)
    names = list(prep.get_feature_names_out())
    assert "OverTime_Yes" in names and "MonthlyIncome" in names
    income = result[:, names.index("MonthlyIncome")]
    assert income.mean() == pytest.approx(0.0, abs=1e-9)
    assert income.std() == pytest.approx(1.0)
