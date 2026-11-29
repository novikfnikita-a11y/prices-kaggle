import re
from pathlib import Path

import hydra
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig

from prices_kaggle.data import exp_target, load_data
from prices_kaggle.tracking import connect


def _resolve_model_uri(raw_uri: str, client: MlflowClient) -> str:
    """Превращает models:/<name>/<alias> в models:/<name>/<version>.

    Аргументы:
        raw_uri: URI модели (runs:/.../model или models:/name/alias|version).
        client: MLflow-клиент для поиска версии по алиасу.

    Возвращает:
        URI с числовой версией или исходный URI, если это не models:/name/alias.
    """
    m = re.match(r"^models:/([^/]+)/(.+)$", raw_uri)
    if not m:
        return raw_uri

    model_name, alias_or_version = m.group(1), m.group(2)

    if alias_or_version.isdigit():
        return raw_uri

    v = client.get_model_version_by_alias(model_name, alias_or_version)
    print(f"  alias '{alias_or_version}' → version {v.version}")
    return f"models:/{model_name}/{v.version}"


def _submission_filename(client: MlflowClient, run_id: str) -> str:
    """Строит имя файла сабмита из тегов и метрик рана.

    Аргументы:
        client: MLflow-клиент.
        run_id: id рана, из которого берутся model/feature_set/cv_rmse_mean.

    Возвращает:
        Имя вида <model>_<feature_set>_rmse<CV>_<run_id[:8]>.csv.
    """
    run = client.get_run(run_id)
    model = run.data.tags["model"]
    feature_set = run.data.tags["feature_set"]
    rmse = run.data.metrics["cv_rmse_mean"]
    return f"{model}_{feature_set}_rmse{round(rmse * 10000)}_{run_id[:8]}.csv"


@hydra.main(
    config_path="../conf",
    config_name="config",
    version_base="1.3",
)
def submit(cfg: DictConfig) -> None:
    """Строит Kaggle-сабмит из модели, сохранённой в MLflow.

    Предсказания модели (лог-пространство) переводятся expm1 и обрезаются
    снизу в 0; сохраняется DataFrame [Id, SalePrice].

    Аргументы:
        cfg: конфиг Hydra; cli.run_id или cli.model_uri задают модель,
            cli.output_path — путь сохранения (по умолчанию data/submissions/).
    """

    client = connect(cfg)

    model_uri = cfg.cli.get("model_uri")
    run_id = cfg.cli.get("run_id")
    output_path = cfg.cli.get("output_path")

    if model_uri is not None:
        model_uri = _resolve_model_uri(model_uri, client)
        m = re.match(r"^models:/([^/]+)/(\d+)$", model_uri)
        if m:
            run_id = client.get_model_version(m.group(1), m.group(2)).run_id
        else:
            m = re.match(r"^runs:/([^/]+)/", model_uri)
            run_id = m.group(1) if m else None
    else:
        model_uri = f"runs:/{run_id}/model"

    if output_path is None:
        output_path = f"data/submissions/{_submission_filename(client, run_id)}"

    project_root = Path(__file__).resolve().parent.parent
    dataset = load_data(config=cfg, project_root=project_root)

    print(f"loading model from {model_uri}")
    pipeline = mlflow.sklearn.load_model(model_uri)

    print("predicting...")
    log_predictions = pipeline.predict(dataset.x_test)
    predictions = np.clip(exp_target(log_predictions), 0, None)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    submission = pd.DataFrame({
        cfg.data.id_column: dataset.test_ids,
        "SalePrice": predictions,
    })
    submission.to_csv(output, index=False)

    print(f"submission saved to {output.resolve()}")
    print(f"shape: {submission.shape}")


if __name__ == "__main__":
    submit()
