from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import DictConfig
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from .data import DatasetBundle, exp_target


class FoldEnsemble(BaseEstimator, RegressorMixin):
    """Ансамбль моделей, обученных на разных CV-фолдах.

    Хранит уже обученные estimators и усредняет их предсказания.

    Аргументы конструктора:
        estimators: список обученных регрессоров (по одному на фолд).
    """

    def __init__(self, estimators: Sequence[Any] = ()):
        self.estimators = estimators

    def fit(self, X=None, y=None) -> "FoldEnsemble":
        """Ничего не обучает (модели уже обучены на фолдах).

        Аргументы:
            X: не используется.
            y: не используется.

        Возвращает:
            self.
        """
        return self

    def predict(self, X) -> np.ndarray:
        """Усредняет предсказания по всем фолд-моделям.

        Аргументы:
            X: признаки в лог-пространстве-совместимом виде (raw DataFrame).

        Возвращает:
            ndarray предсказаний (log1p SalePrice), усреднённых по фолдам.
        """
        return np.mean(
            [estimator.predict(X) for estimator in self.estimators],
            axis=0,
        )


@dataclass
class TrainingResult:
    """Результат обучения и CV.

    metrics: cv_rmse_mean / cv_rmse_std по фолдам.
    fold_metrics: DataFrame с RMSE каждого фолда.
    test_predictions: DataFrame [Id, SalePrice] в исходном масштабе цены.
    model: финальная модель (FoldEnsemble или одиночный Pipeline).
    """

    metrics: dict[str, float]
    fold_metrics: pd.DataFrame
    test_predictions: pd.DataFrame
    model: Any


def _build_model(
    ensemble: bool,
    pipeline: Pipeline,
    fold_estimators: list[Pipeline] | None,
    X: pd.DataFrame,
    y: pd.Series,
) -> Any:
    """Собирает финальную модель: ансамбль фолдов или один fit на всём train.

    Аргументы:
        ensemble: True — вернуть FoldEnsemble из fold_estimators; False —
            обучить копию pipeline на всех данных.
        pipeline: шаблон pipeline (для режима без ансамбля).
        fold_estimators: обученные на фолдах pipelines (для ансамбля).
        X: признаки обучающей выборки.
        y: лог-таргет обучающей выборки.

    Возвращает:
        FoldEnsemble или обученный Pipeline.
    """
    if ensemble:
        return FoldEnsemble(estimators=fold_estimators)
    return clone(pipeline).fit(X, y)


def train_model(
    pipeline: Pipeline,
    dataset: DatasetBundle,
    cv_config: DictConfig,
    id_column: str = "Id",
) -> TrainingResult:
    """Кросс-валидирует pipeline и строит финальную модель + сабмит-предсказания.

    Аргументы:
        pipeline: собранный sklearn Pipeline с регрессором.
        dataset: DatasetBundle с признаками train/test и лог-таргетом train.
        cv_config: конфиг cv (splitter и ensemble).
        id_column: имя id-колонки теста в сабмите.

    Возвращает:
        TrainingResult: метрики CV, пер-фолд метрики, тестовые предсказания
        [Id, SalePrice] (expm1, обрезаны снизу в 0) и финальную модель.
    """
    X = dataset.x_train
    y = dataset.y_train
    X_test = dataset.x_test

    ensemble = cv_config.get("ensemble", True)

    splitter = instantiate(cv_config.splitter)

    print(f"\n cv started (ensemble={ensemble})")

    cv_results = cross_validate(
        pipeline,
        X,
        y,
        cv=splitter,
        scoring="neg_root_mean_squared_error",
        return_estimator=ensemble,
        error_score="raise",
    )

    fold_scores = -cv_results["test_score"]
    n_folds = len(fold_scores)

    fold_results = [
        {"fold": i + 1, "rmse": float(score)}
        for i, score in enumerate(fold_scores)
    ]

    for rec in fold_results:
        print(f" fold {rec['fold']}/{n_folds}")
        print(f"  rmse: {rec['rmse']:.4f}")

    fold_metrics_df = pd.DataFrame(fold_results)

    cv_rmse_mean = float(np.mean(fold_scores))
    cv_rmse_std = float(np.std(fold_scores, ddof=1)) if n_folds > 1 else 0.0

    metrics = {
        "cv_rmse_mean": cv_rmse_mean,
        "cv_rmse_std": cv_rmse_std,
    }

    print(f"\n building final model (ensemble={ensemble})")

    fold_estimators = list(cv_results["estimator"]) if ensemble else None
    model = _build_model(ensemble, pipeline, fold_estimators, X, y)

    test_log_predictions = model.predict(X_test)
    test_predictions_array = np.clip(exp_target(test_log_predictions), 0, None)

    test_predictions_df = pd.DataFrame({
        id_column: dataset.test_ids.to_numpy(),
        "SalePrice": test_predictions_array,
    })

    print("\n cv finished")
    print(f"cv rmse mean: {cv_rmse_mean:.4f}")
    print(f"cv rmse std:  {cv_rmse_std:.4f}")

    return TrainingResult(
        metrics=metrics,
        fold_metrics=fold_metrics_df,
        test_predictions=test_predictions_df,
        model=model,
    )
