"""2. Состав столбцов и значения: некорректные данные останавливают обработку
с сообщением о проблемном столбце."""

import pytest

from attrition.data import DataValidationError, load_data, validate_data
from attrition.pipeline import run_pipeline


def test_valid_data_passes(valid_csv):
    df = load_data(valid_csv)
    assert validate_data(df) is df


# --- пример 1: нет обязательного столбца ---------------------------------------------------

def test_missing_required_column_is_reported(missing_column_csv):
    df = load_data(missing_column_csv)
    with pytest.raises(DataValidationError) as error:
        validate_data(df)
    assert error.value.column == "OverTime"
    assert "OverTime" in str(error.value)
    assert "отсутствует" in str(error.value)


def test_renamed_required_column_is_reported(valid_csv):
    df = load_data(valid_csv).rename(columns={"MonthlyIncome": "Income"})
    with pytest.raises(DataValidationError, match="MonthlyIncome"):
        validate_data(df)


# --- пример 2: недопустимые значения -------------------------------------------------------

def test_text_in_numeric_column_is_reported(bad_numeric_csv):
    df = load_data(bad_numeric_csv)
    with pytest.raises(DataValidationError) as error:
        validate_data(df)
    assert error.value.column == "MonthlyIncome"
    assert "пять тысяч" in str(error.value)
    assert "строке 3" in str(error.value)


def test_unknown_target_label_is_reported(bad_target_csv):
    df = load_data(bad_target_csv)
    with pytest.raises(DataValidationError) as error:
        validate_data(df)
    assert error.value.column == "Attrition"
    assert "Maybe" in str(error.value)
    assert "строке 5" in str(error.value)


def test_unknown_category_is_reported(valid_csv):
    df = load_data(valid_csv)
    df.loc[7, "OverTime"] = "Sometimes"
    with pytest.raises(DataValidationError, match="OverTime"):
        validate_data(df)


# --- пайплайн действительно останавливается ------------------------------------------------

@pytest.mark.parametrize("fixture_name, column", [
    ("missing_column_csv", "OverTime"),
    ("bad_numeric_csv", "MonthlyIncome"),
    ("bad_target_csv", "Attrition"),
])
def test_pipeline_stops_on_invalid_data(request, fixture_name, column):
    path = request.getfixturevalue(fixture_name)
    with pytest.raises(DataValidationError) as error:
        run_pipeline(path)
    assert error.value.column == column
