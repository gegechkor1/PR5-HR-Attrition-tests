"""4. Разбиение данных на обучающую и тестовую выборки."""

import pandas as pd

from attrition.data import clean_data, load_data, split_data, split_features_target


def make_small_set():
    """20 объектов с уникальными индексами 100..119; цель однозначно определяется индексом."""
    index = range(100, 120)
    X = pd.DataFrame({"feature": [i * 10 for i in index]}, index=index)
    y = pd.Series([i % 2 for i in index], index=index, name="target")
    return X, y


def test_no_row_in_both_train_and_test():
    X, y = make_small_set()
    X_train, X_test, _, _ = split_data(X, y, test_size=0.25)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_all_rows_are_used_once():
    X, y = make_small_set()
    X_train, X_test, _, _ = split_data(X, y, test_size=0.25)
    assert sorted(X_train.index.tolist() + X_test.index.tolist()) == list(X.index)
    assert len(X_test) == 5


def test_each_row_keeps_its_target():
    X, y = make_small_set()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.25)
    for X_part, y_part in [(X_train, y_train), (X_test, y_test)]:
        assert list(X_part.index) == list(y_part.index)
        for idx in X_part.index:
            assert y_part[idx] == y[idx]
            assert X_part.loc[idx, "feature"] == idx * 10


def test_split_on_project_data_keeps_target_and_stratifies(valid_csv):
    df = clean_data(load_data(valid_csv))
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert set(X_train.index).isdisjoint(X_test.index)
    # целевое значение совпадает с исходной меткой Attrition этой же строки
    expected = (df.loc[y_test.index, "Attrition"] == "Yes").astype(int)
    assert y_test.equals(expected)
    # стратификация: в тесте 3 уволившихся из 20 (15 % как во всём фрагменте)
    assert len(y_test) == 20 and y_test.sum() == 3


def test_split_is_reproducible():
    X, y = make_small_set()
    first = split_data(X, y, test_size=0.25)[1].index.tolist()
    second = split_data(X, y, test_size=0.25)[1].index.tolist()
    assert first == second
