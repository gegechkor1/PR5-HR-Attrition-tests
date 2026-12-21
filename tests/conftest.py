"""Общие фикстуры: пути к тестовым фрагментам данных."""

from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).parent
DATA_DIR = TESTS_DIR / "data"
FULL_DATASET = TESTS_DIR.parent / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"


@pytest.fixture
def valid_csv():
    """Первые 100 строк исходного датасета (85 «No», 15 «Yes»), формат проекта без изменений."""
    return DATA_DIR / "sample_valid.csv"


@pytest.fixture
def missing_column_csv():
    """10 строк без обязательного столбца OverTime."""
    return DATA_DIR / "sample_missing_column.csv"


@pytest.fixture
def bad_numeric_csv():
    """10 строк, в строке 3 столбца MonthlyIncome — текст «пять тысяч»."""
    return DATA_DIR / "sample_bad_numeric.csv"


@pytest.fixture
def bad_target_csv():
    """10 строк, в строке 5 целевой столбец Attrition = «Maybe»."""
    return DATA_DIR / "sample_bad_target.csv"


@pytest.fixture
def full_dataset():
    return FULL_DATASET
