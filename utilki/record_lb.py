import hydra
from omegaconf import DictConfig

from prices_kaggle.tracking import connect


@hydra.main(
    config_path="../conf",
    config_name="config",
    version_base="1.3",
)
def record_lb(cfg: DictConfig) -> None:
    """Записывает скор с Kaggle-лидерборда в ран MLflow.

    Пишет метрику lb_<source> и тег lb_source в указанный ран.

    Аргументы:
        cfg: конфиг Hydra; cli.run_id — ран, cli.score — скор,
            cli.source — имя метрики (public/private).
    """

    client = connect(cfg)

    run_id = cfg.cli.get("run_id")
    score = cfg.cli.get("score")
    source = cfg.cli.get("source", "public")

    client.log_metric(run_id, f"lb_{source}", float(score))
    client.set_tag(run_id, "lb_source", str(source))

    run = client.get_run(run_id)
    model = run.data.tags["model"]
    feature_set = run.data.tags["feature_set"]
    rmse = run.data.metrics["cv_rmse_mean"]
    print(
        f"run {run_id[:8]} | {model}_{feature_set} | cv_rmse={rmse:.4f} "
        f"-> lb_{source}={float(score):.5f}"
    )


if __name__ == "__main__":
    record_lb()
