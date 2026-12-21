"""Загрузка, проверка, очистка и разбиение данных."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (CATEGORICAL_VALUES, COLUMNS_TO_DROP, NUMERIC_FEATURES, RANDOM_STATE,
                     REQUIRED_COLUMNS, TARGET, TARGET_MAPPING, TEST_SIZE)


class DataValidationError(ValueError):
    """Данные не прошли проверку. В атрибуте column — столбец, где найдена проблема."""

    def __init__(self, column, message):
        self.column = column
        super().__init__(f"Столбец '{column}': {message}")


def load_data(path):
    """Читает CSV-файл датасета и возвращает DataFrame.

    Если файла нет, выбрасывает FileNotFoundError с понятным сообщением.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")
    # utf-8-sig — на случай, если файл сохранён с меткой BOM
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_data(df):
    """Проверяет состав столбцов и значения. При первой проблеме останавливает обработку
    и выбрасывает DataValidationError с названием столбца."""
    # 1. все обязательные столбцы на месте
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            raise DataValidationError(column, "обязательный столбец отсутствует")

    # 2. в числовых столбцах только числа (пропуск допустим, текст — нет)
    for column in NUMERIC_FEATURES:
        values = df[column]
        as_numbers = pd.to_numeric(values, errors="coerce")
        bad = values.notna() & as_numbers.isna()
        if bad.any():
            row = bad.idxmax()
            raise DataValidationError(
                column, f"нечисловое значение {values[row]!r} в строке {row}")

    # 3. целевой класс — только известные метки, без пропусков
    bad = ~df[TARGET].isin(TARGET_MAPPING)
    if bad.any():
        row = bad.idxmax()
        raise DataValidationError(
            TARGET, f"неизвестная метка класса {df[TARGET][row]!r} в строке {row}; "
                    f"допустимы {sorted(TARGET_MAPPING)}")

    # 4. категориальные признаки — только значения из справочника
    for column, allowed in CATEGORICAL_VALUES.items():
        bad = df[column].notna() & ~df[column].isin(allowed)
        if bad.any():
            row = bad.idxmax()
            raise DataValidationError(
                column, f"недопустимое значение {df[column][row]!r} в строке {row}")
    return df


def clean_data(df):
    """Очистка из ПР3: дубликаты, служебные столбцы, логические ошибки NumCompaniesWorked."""
    df = df.drop_duplicates().drop(columns=COLUMNS_TO_DROP, errors="ignore").copy()
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].apply(pd.to_numeric)

    # компании считаются вместе с текущей: 0 невозможно, 1 при стаже до компании — противоречие
    prev_years = df["TotalWorkingYears"] - df["YearsAtCompany"]
    bad_ncw = (df["NumCompaniesWorked"] == 0) | ((df["NumCompaniesWorked"] == 1) & (prev_years > 0))
    df.loc[bad_ncw, "NumCompaniesWorked"] = np.nan
    return df


def split_features_target(df):
    """Делит таблицу на признаки X и целевую переменную y (No -> 0, Yes -> 1)."""
    y = df[TARGET].map(TARGET_MAPPING).astype(int)
    X = df.drop(columns=TARGET)
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Стратифицированное разбиение на обучающую и тестовую выборки."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
