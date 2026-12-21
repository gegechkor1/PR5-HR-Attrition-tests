"""Предобработка признаков (схема из ПР3). Каждый шаг вынесен в отдельную функцию,
чтобы его можно было проверить тестом и переиспользовать в пайплайне."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

from .config import (BINARY_FEATURES, NOMINAL_FEATURES, NUMERIC_FEATURES, ORDINAL_SCALES,
                     SKEW_THRESHOLD, TRAVEL_ORDER)


def numeric_imputer():
    """Заполнение пропусков медианой обучающей выборки."""
    return SimpleImputer(strategy="median")


def log_transformer():
    """log(1 + x): уменьшает правую асимметрию."""
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def travel_encoder():
    """BusinessTravel: порядок Non-Travel < Travel_Rarely < Travel_Frequently, затем шкала [0, 1]."""
    return Pipeline([
        ("encode", OrdinalEncoder(categories=[TRAVEL_ORDER])),
        ("scale", MinMaxScaler()),
    ])


def binary_encoder():
    """Бинарные признаки -> один столбец 0/1."""
    return OneHotEncoder(drop="if_binary", handle_unknown="ignore")


def nominal_encoder():
    """Номинальные признаки -> one-hot; неизвестная категория -> нулевой вектор."""
    return OneHotEncoder(handle_unknown="ignore")


def split_by_skew(X_train, threshold=SKEW_THRESHOLD):
    """Делит непрерывные признаки на скошенные и близкие к симметричным по train."""
    continuous = [c for c in NUMERIC_FEATURES if c not in ORDINAL_SCALES]
    skew = X_train[continuous].skew()
    skewed = [c for c in continuous if skew[c] > threshold]
    symmetric = [c for c in continuous if skew[c] <= threshold]
    return skewed, symmetric


def build_preprocessor(X_train):
    """Собирает ColumnTransformer. Асимметрия считается только по обучающим данным."""
    skewed, symmetric = split_by_skew(X_train)
    return ColumnTransformer([
        ("skewed", Pipeline([("impute", numeric_imputer()), ("log", log_transformer()),
                             ("scale", StandardScaler())]), skewed),
        ("symmetric", Pipeline([("impute", numeric_imputer()),
                                ("scale", StandardScaler())]), symmetric),
        ("ordinal_scales", Pipeline([("impute", numeric_imputer()),
                                     ("scale", MinMaxScaler())]), ORDINAL_SCALES),
        ("travel", travel_encoder(), ["BusinessTravel"]),
        ("binary", binary_encoder(), BINARY_FEATURES),
        ("nominal", nominal_encoder(), NOMINAL_FEATURES),
    ], verbose_feature_names_out=False)
