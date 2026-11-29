import hashlib
import json
from typing import Any, Mapping

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import ModelSignature, infer_signature
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf


def connect(cfg: DictConfig) -> MlflowClient:
    """Ставит tracking URI из конфига и возвращает клиент MLflow.

    Аргументы:
        cfg: конфиг с mlflow.tracking_uri.

    Возвращает:
        MlflowClient, привязанный к этому tracking URI.
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    return MlflowClient(cfg.mlflow.tracking_uri)


def config_fingerprint(cfg: DictConfig, ignore_tuning: bool = True) -> str:
    """Считает хеш конфига для имени рана и тега config_hash.

    Аргументы:
        cfg: полный конфиг Hydra.
        ignore_tuning: если True, из хеша исключаются tuning и model.search.

    Возвращает:
        Короткий (8 символов) sha256-хеш значимой части конфига.
    """
    data = OmegaConf.to_container(cfg, resolve=True)
    for key in ("hydra", "mlflow", "cli"):
        data.pop(key, None)
    if ignore_tuning:
        data.pop("tuning", None)
        data["model"].pop("search", None)
    payload = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def flatten_config(cfg: DictConfig) -> dict:
    """Разворачивает вложенный конфиг в плоский dict ключей через точку.

    Аргументы:
        cfg: конфиг Hydra (резолвится в обычные типы).

    Возвращает:
        dict, где вложенные ключи соединены точкой, а списки — строками
        через запятую (готово для mlflow.log_params).
    """
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    result: dict[str, Any] = {}

    def _walk(current: dict, parent_key: str = "") -> None:
        for key, value in current.items():
            new_key = f"{parent_key}.{key}" if parent_key else key
            if isinstance(value, dict):
                _walk(value, new_key)
            elif isinstance(value, list):
                result[new_key] = ",".join(map(str, value))
            else:
                result[new_key] = value

    _walk(cfg_dict)
    return result


def log_config(cfg: DictConfig) -> None:
    """Сохраняет резолвленный конфиг в артефакт config/resolved_config.json.

    Аргументы:
        cfg: конфиг Hydra.
    """
    mlflow.log_dict(
        OmegaConf.to_container(cfg, resolve=True),
        "config/resolved_config.json",
    )


def log_params(cfg: DictConfig) -> None:
    """Логирует все ключи конфига как параметры рана (строкой).

    Аргументы:
        cfg: конфиг Hydra.
    """
    params = {
        key: str(value) for key, value in flatten_config(cfg).items()
    }
    mlflow.log_params(params)


def cv_label(cfg: DictConfig) -> str:
    """Строит короткую метку сплиттера для тега cv.

    Аргументы:
        cfg: конфиг с cv.splitter (_target_ и, обычно, n_splits).

    Возвращает:
        Строку вида "<Splitter>_<n_splits>" (или без числа, если нет n_splits).
    """
    splitter = cfg.cv.splitter
    name = str(splitter.get("_target_", "splitter")).rsplit(".", 1)[-1]
    n_splits = splitter.get("n_splits")
    return f"{name}_{n_splits}" if n_splits else name


def model_label(cfg: DictConfig) -> str:
    """Имя модели для тегов и имени рана: ансамбль или одиночная модель.

    Аргументы:
        cfg: конфиг Hydra.

    Возвращает:
        cfg.ensemble.name, если задан ансамбль, иначе cfg.model.name.
    """
    return str(cfg.ensemble.get("name") or cfg.model.name)


def log_tags(cfg: DictConfig, config_hash: str) -> None:
    """Проставляет теги рана для фильтрации в UI.

    Аргументы:
        cfg: конфиг Hydra.
        config_hash: хеш конфига из config_fingerprint.
    """
    tags = {
        "model": model_label(cfg),
        "seed": str(cfg.seed),
        "cv": cv_label(cfg),
        "feature_set": str(cfg.feature_set.name),
        "config_hash": config_hash,
    }
    mlflow.set_tags(tags)


def log_selected_features(features: list[str]) -> None:
    """Логирует число и список признаков, поданных в estimator.

    Аргументы:
        features: имена колонок на входе estimator'а.
    """
    mlflow.log_param("n_selected_features", len(features))
    mlflow.log_dict({"selected_features": features}, "features/selected_features.json")


def log_metrics(metrics: Mapping[str, float]) -> None:
    """Логирует числовые метрики рана.

    Аргументы:
        metrics: отображение имя метрики -> значение.
    """
    mlflow.log_metrics(dict(metrics))


def _log_csv(dataframe: pd.DataFrame, path: str) -> None:
    """Сохраняет DataFrame как CSV-артефакт рана.

    Аргументы:
        dataframe: данные для записи.
        path: путь артефакта внутри рана.
    """
    mlflow.log_text(dataframe.to_csv(index=False), path)


def log_fold_metrics(fold_metrics: pd.DataFrame) -> None:
    """Сохраняет пер-фолд метрики в metrics/fold_metrics.csv.

    Аргументы:
        fold_metrics: DataFrame [fold, rmse].
    """
    _log_csv(fold_metrics, "metrics/fold_metrics.csv")


def log_submission(predictions: pd.DataFrame) -> None:
    """Сохраняет сабмит-предсказания в submission/submission.csv.

    Аргументы:
        predictions: DataFrame [Id, SalePrice] в исходном масштабе цены.
    """
    _log_csv(predictions, "submission/submission.csv")


def log_model(model: Any, X_train_sample: pd.DataFrame | None = None) -> str:
    """Логирует модель (cloudpickle) вместе с сигнатурой.

    Аргументы:
        model: обученная модель (может содержать кастомные классы).
        X_train_sample: пример входных строк для вывода сигнатуры или None.

    Возвращает:
        URI модели вида runs:/<run_id>/model.
    """
    signature: ModelSignature | None = None
    if X_train_sample is not None:
        signature = infer_signature(X_train_sample, model.predict(X_train_sample))

    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        serialization_format="cloudpickle",
    )
    return f"runs:/{mlflow.active_run().info.run_id}/model"


def register_model(
    model_uri: str,
    name: str,
    tags: dict,
    description: str,
    max_rmse: float | None = None,
) -> None:
    """Регистрирует модель и ставит алиас champion.

    Регистрирует только если CV RMSE не хуже max_rmse (когда порог задан).

    Аргументы:
        model_uri: URI модели (runs:/.../model).
        name: имя registered model.
        tags: теги версии модели; обязательно содержит cv_rmse_mean.
        description: описание registered model.
        max_rmse: порог качества; версия пропускается, если RMSE больше.
    """
    current_rmse = float(tags["cv_rmse_mean"])

    if max_rmse is not None and current_rmse > max_rmse:
        print(
            f"  rmse {current_rmse:.4f} > max_rmse {max_rmse:.4f},"
            " skipping"
        )
        return

    result = mlflow.register_model(model_uri=model_uri, name=name, tags=tags)

    client = MlflowClient()
    client.update_registered_model(name=name, description=description)

    client.set_registered_model_alias(name, "champion", result.version)
    print(f"  alias 'champion' -> version {result.version}")
