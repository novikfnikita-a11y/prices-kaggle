from __future__ import annotations

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Построчно, без статистик по датасету — одинаково для train и test;
    пропуски в object-колонках заменяются на "None".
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
