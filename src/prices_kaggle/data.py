from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import DictConfig


@dataclass(frozen=True)
class DatasetBundle:
    """Данные, которые pipeline получает на вход обучения и предсказания.

    x_train: признаки train (все колонки train.csv кроме target и id).
    y_train: log1p(SalePrice) обучающей выборки.
    x_test: признаки test.csv в том же порядке колонок, что и x_train.
    test_ids: колонка Id теста для формирования сабмита.
    """

    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    test_ids: pd.Series


def log_target(sale_price: pd.Series) -> pd.Series:
    """Переводит цены в лог-пространство для обучения и CV-метрики.

    Аргументы:
        sale_price: цены продажи (Series[float]).

    Возвращает:
        log1p(sale_price) — Series[float] той же длины и с тем же индексом.
    """
    return np.log1p(sale_price)


def exp_target(log_price) -> pd.Series | np.ndarray:
    """Обратное к log_target преобразование для предсказаний.

    Аргументы:
        log_price: предсказания модели в лог-пространстве (ndarray или Series).

    Возвращает:
        expm1(log_price) — цены в исходном масштабе (доллары).
    """
    return np.expm1(log_price)


def load_data(config: DictConfig, project_root: str | Path) -> DatasetBundle:
    """Читает train/test и разделяет их на признаки, target и id.

    Аргументы:
        config: конфиг Hydra с секцией data (train_path, test_path, target,
            id_column).
        project_root: корень проекта, относительно которого лежат пути к файлам.

    Возвращает:
        DatasetBundle с признаками train/test, лог-таргетом и id теста.
    """
    root = Path(project_root).expanduser().resolve()
    data_config = config.data
    target_column = str(data_config.target)
    id_column = str(data_config.id_column)

    train_df = pd.read_csv(root / str(data_config.train_path))
    test_df = pd.read_csv(root / str(data_config.test_path))

    feature_columns = [
        column
        for column in train_df.columns
        if column not in {target_column, id_column}
    ]

    return DatasetBundle(
        x_train=train_df[feature_columns].copy(),
        y_train=log_target(train_df[target_column]).copy(),
        x_test=test_df[feature_columns].copy(),
        test_ids=test_df[id_column].copy(),
    )
