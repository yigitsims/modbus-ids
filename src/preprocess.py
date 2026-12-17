"""Veri ön işleme: zaman bazlı ayrım, eksik veri, kodlama, ölçekleme.

Veri sızıntısını önlemek için iki kural uygulanır:
  1. Eğitim/test ayrımı rastgele değil, zaman eksenine göre yapılır
     (ilk %70 eğitim, son %30 test). Aynı saldırı bölümünün komşu pencereleri
     hem eğitimde hem testte bulunamaz.
  2. Doldurma (imputation), ölçekleme ve kodlama adımları bir sklearn
     Pipeline içindedir; parametreleri yalnızca eğitim verisinden öğrenilir.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def temporal_split(df: pd.DataFrame, frac: float = C.TRAIN_FRACTION):
    cut = frac * C.SIM_DURATION_S
    train = df[df["t_baslangic"] < cut].reset_index(drop=True)
    test = df[df["t_baslangic"] >= cut].reset_index(drop=True)
    return train, test


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        # Eksik değerler: medyan ile doldurulur, ayrıca "eksikti" bilgisi
        # ayrı bir 0/1 sütun olarak korunur (yazma yokluğu da bir bilgidir).
        ("doldur", SimpleImputer(strategy="median", add_indicator=True)),
        ("olcekle", StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("sayisal", numeric, NUMERIC_FEATURES),
        ("kategorik", categorical, CATEGORICAL_FEATURES),
    ])


def feature_names(pre: ColumnTransformer) -> list[str]:
    names = []
    for n in pre.get_feature_names_out():
        n = n.split("__", 1)[1]
        n = n.replace("missingindicator_", "eksik_")
        names.append(n)
    return names


def X_y(df: pd.DataFrame):
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], df["etiket"].to_numpy()
