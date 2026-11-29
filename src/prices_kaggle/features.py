from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Строит производные признаки дома и чистит категориальные пропуски.

    Работает построчно (без статистик по датасету), поэтому вызывается
    до sklearn-pipeline и одинаково для train и test.

    Аргументы:
        df: сырые признаки одной выборки — DataFrame со всеми колонками
            соревнования (без SalePrice и Id).

    Возвращает:
        Копию df с новыми числовыми/категориальными колонками (TotalSF,
        TotalBath, TotalPorch, Age, RemodAge, GarageAge, OverallGrade,
        QualGrLiv, Neighborhood_Qual и флагами Has*) и с пропусками в
        object-колонках, заменёнными на строку "None".
    """
    df = df.copy()

    df["MSSubClass"] = df["MSSubClass"].astype(str)

    df["LotArea_log"] = np.log1p(df["LotArea"])
    df["GrLivArea_log"] = np.log1p(df["GrLivArea"])

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalSF_log"] = np.log1p(df["TotalSF"])
    df["TotalBath"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )
    df["TotalPorch"] = (
        df["WoodDeckSF"]
        + df["OpenPorchSF"]
        + df["EnclosedPorch"]
        + df["3SsnPorch"]
        + df["ScreenPorch"]
    )

    df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)

    df["Age"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["GarageAge"] = df["YrSold"] - df["GarageYrBlt"]

    df["OverallGrade"] = df["OverallQual"] * df["OverallCond"]
    df["QualGrLiv"] = df["OverallQual"] * df["GrLivArea_log"]
    df["Neighborhood_Qual"] = (
        df["Neighborhood"] + "_" + df["OverallQual"].astype(str)
    )

    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].fillna("None")

    return df
