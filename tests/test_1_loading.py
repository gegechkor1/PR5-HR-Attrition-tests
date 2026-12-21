"""1. Чтение данных из файла."""

import pandas as pd
import pytest

from attrition.config import REQUIRED_COLUMNS
from attrition.data import load_data

ORIGINAL_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate", "Department", "DistanceFromHome",
    "Education", "EducationField", "EmployeeCount", "EmployeeNumber", "EnvironmentSatisfaction",
    "Gender", "HourlyRate", "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
    "MaritalStatus", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "Over18", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StandardHours",
    "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]


def test_load_returns_dataframe_with_expected_columns(valid_csv):
    df = load_data(valid_csv)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ORIGINAL_COLUMNS
    assert set(REQUIRED_COLUMNS) <= set(df.columns)


def test_load_returns_expected_number_of_rows(valid_csv):
    df = load_data(valid_csv)
    assert df.shape == (100, 35)


def test_load_returns_expected_values(valid_csv):
    df = load_data(valid_csv)
    first = df.iloc[0]
    # первая строка исходного датасета — известна заранее
    assert first["EmployeeNumber"] == 1
    assert first["Age"] == 41
    assert first["Attrition"] == "Yes"
    assert first["BusinessTravel"] == "Travel_Rarely"
    assert first["MonthlyIncome"] == 5993
    assert first["OverTime"] == "Yes"
    # распределение классов во фрагменте
    assert df["Attrition"].value_counts().to_dict() == {"No": 85, "Yes": 15}
    # числовые столбцы прочитаны как числа, а не как текст
    assert pd.api.types.is_integer_dtype(df["MonthlyIncome"])


def test_load_full_original_file(full_dataset):
    """Исходный файл проекта целиком: 1470 сотрудников, 35 столбцов."""
    df = load_data(full_dataset)
    assert df.shape == (1470, 35)
    assert list(df.columns) == ORIGINAL_COLUMNS


def test_missing_file_raises_clear_error(tmp_path):
    missing = tmp_path / "no_such_file.csv"
    with pytest.raises(FileNotFoundError, match="Файл с данными не найден"):
        load_data(missing)


def test_missing_file_error_names_the_path(tmp_path):
    missing = tmp_path / "no_such_file.csv"
    with pytest.raises(FileNotFoundError) as error:
        load_data(missing)
    assert "no_such_file.csv" in str(error.value)
