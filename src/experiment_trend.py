"""Trend-feature experiment: does a long-run time trend help demand forecasting?

Compares the current best feature set (``calendar_temp``) with the same features plus
``trend_days`` (days since the start of the data), for a tree model and a linear model.
Every candidate is a tracked MLflow run (stage = ``trend_experiment``) with CV, test and
2020 distribution-shift metrics, so the effect can be read straight from the MLflow UI.

Why it is interesting: tree models cannot extrapolate beyond the trend values they saw in
training, so the trend feature may help in CV and the test half-year but not on 2020 data.

Usage:
    python -m src.prepare_data
    python -m src.experiment_trend            # logs to the tracking URI in the environment
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src import config
from src.train import build_model, cv_scores, regression_metrics, setup_mlflow

logger = logging.getLogger(__name__)

BASE_SET = "calendar_temp"
TREND_SET = "calendar_temp_trend"
MODEL_TYPES = ["hist_gradient_boosting", "linear_regression"]


def tuned_params(model_type: str, meta_path: Path = config.MODEL_META_PATH) -> dict:
    """Use the tuned hyperparameters of the selected model for a fair comparison."""
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("model_type") == model_type:
            return dict(meta.get("params", {}))
    return {}


def run_trend_experiment(
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    tracking_uri: str = config.MLFLOW_TRACKING_URI,
    artifact_root: str = config.MLFLOW_ARTIFACT_ROOT,
    cv_splits: int = 5,
    cv_test_days: int = 90,
    model_types: list[str] | None = None,
) -> pd.DataFrame:
    parse = [config.DATETIME_COL]
    train = pd.read_csv(processed_dir / "train.csv", parse_dates=parse)
    test = pd.read_csv(processed_dir / "test.csv", parse_dates=parse)
    shift = pd.read_csv(processed_dir / "shift_2020.csv", parse_dates=parse)
    for name, frame in (("train", train), ("test", test), ("shift_2020", shift)):
        if config.TREND_COL not in frame.columns:
            raise ValueError(
                f"{name}.csv has no '{config.TREND_COL}' column. "
                "Re-run `python -m src.prepare_data` first."
            )

    setup_mlflow(tracking_uri, artifact_root)
    cv = TimeSeriesSplit(n_splits=cv_splits, test_size=24 * cv_test_days, gap=24)
    rows = []
    for model_type in model_types or MODEL_TYPES:
        params = tuned_params(model_type)
        for fs_name in (BASE_SET, TREND_SET):
            features = config.FEATURE_SETS[fs_name]
            with mlflow.start_run(run_name=f"trend__{model_type}__{fs_name}"):
                mlflow.set_tags(
                    {
                        "stage": "trend_experiment",
                        "model_type": model_type,
                        "feature_set": fs_name,
                        "has_trend": str(fs_name == TREND_SET),
                        "owner": config.MLFLOW_OWNER,
                    }
                )
                mlflow.log_params({"model_type": model_type, "feature_set": fs_name, **params})
                scores = cv_scores(
                    build_model(model_type, features, params),
                    train[features],
                    train[config.TARGET],
                    cv,
                )
                model = build_model(model_type, features, params)
                model.fit(train[features], train[config.TARGET])
                test_m = regression_metrics(
                    test[config.TARGET], model.predict(test[features]), "test_"
                )
                shift_m = regression_metrics(
                    shift[config.TARGET], model.predict(shift[features]), "shift2020_"
                )
                mlflow.log_metrics({**scores, **test_m, **shift_m})
                row = {
                    "model_type": model_type,
                    "feature_set": fs_name,
                    "cv_rmse": scores["cv_rmse_mean"],
                    "test_rmse": test_m["test_rmse"],
                    "test_mape_pct": test_m["test_mape_pct"],
                    "shift2020_rmse": shift_m["shift2020_rmse"],
                }
                rows.append(row)
                logger.info(
                    "  %-24s %-20s cv=%.2f test=%.2f 2020=%.2f",
                    model_type,
                    fs_name,
                    row["cv_rmse"],
                    row["test_rmse"],
                    row["shift2020_rmse"],
                )

    results = pd.DataFrame(rows)
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(reports_dir / "trend_experiment.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    results = run_trend_experiment(cv_splits=args.cv_splits)
    print(results.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
