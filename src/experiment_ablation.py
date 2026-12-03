"""Feature ablation: how much does each feature (or feature group) really matter?

Starts from the chosen feature set (default ``calendar_temp_trend``) and re-trains the same
model with one feature removed at a time, then with whole groups removed (calendar, weather,
trend). The increase in cross-validated RMSE over the full set is the cost of losing that
feature. Every candidate is an MLflow run (stage = ``ablation``) with CV, test and 2020
metrics.

Usage:
    python -m src.prepare_data
    python -m src.experiment_ablation [--feature-set calendar_temp_trend]
"""

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src import config
from src.experiment_trend import tuned_params
from src.train import build_model, cv_scores, regression_metrics, setup_mlflow

MODEL_TYPE = "hist_gradient_boosting"
GROUPS = {
    "calendar": config.CALENDAR_COLS,
    "temperature": config.TEMP_COLS,
    "trend": [config.TREND_COL],
}


def ablation_plan(features: list[str]) -> list[tuple[str, str, list[str]]]:
    """(run name, what was removed, remaining features); the first entry is the full set."""
    plan = [("full", "none", list(features))]
    for feature in features:
        plan.append((f"drop_{feature}", feature, [f for f in features if f != feature]))
    for group, members in GROUPS.items():
        present = [m for m in members if m in features]
        remaining = [f for f in features if f not in present]
        if present and remaining:
            plan.append((f"drop_group_{group}", group, remaining))
    return plan


def run_ablation(
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    tracking_uri: str = config.MLFLOW_TRACKING_URI,
    artifact_root: str = config.MLFLOW_ARTIFACT_ROOT,
    feature_set: str = "calendar_temp_trend",
    model_type: str = MODEL_TYPE,
    cv_splits: int = 5,
    cv_test_days: int = 90,
) -> pd.DataFrame:
    parse = [config.DATETIME_COL]
    train = pd.read_csv(processed_dir / "train.csv", parse_dates=parse)
    test = pd.read_csv(processed_dir / "test.csv", parse_dates=parse)
    shift = pd.read_csv(processed_dir / "shift_2020.csv", parse_dates=parse)
    params = tuned_params(model_type)
    cv = TimeSeriesSplit(n_splits=cv_splits, test_size=24 * cv_test_days, gap=24)

    setup_mlflow(tracking_uri, artifact_root)
    rows = []
    for name, removed, features in ablation_plan(config.FEATURE_SETS[feature_set]):
        with mlflow.start_run(run_name=f"ablation__{name}"):
            mlflow.set_tags(
                {
                    "stage": "ablation",
                    "model_type": model_type,
                    "base_feature_set": feature_set,
                    "removed": removed,
                    "owner": config.MLFLOW_OWNER,
                }
            )
            mlflow.log_params({"model_type": model_type, "n_features": len(features), **params})
            scores = cv_scores(
                build_model(model_type, features, params),
                train[features],
                train[config.TARGET],
                cv,
            )
            model = build_model(model_type, features, params)
            model.fit(train[features], train[config.TARGET])
            test_m = regression_metrics(test[config.TARGET], model.predict(test[features]), "test_")
            shift_m = regression_metrics(
                shift[config.TARGET], model.predict(shift[features]), "shift2020_"
            )
            mlflow.log_metrics({**scores, **test_m, **shift_m})
            rows.append(
                {
                    "run": name,
                    "removed": removed,
                    "n_features": len(features),
                    "cv_rmse": round(scores["cv_rmse_mean"], 2),
                    "test_rmse": round(test_m["test_rmse"], 2),
                    "shift2020_rmse": round(shift_m["shift2020_rmse"], 2),
                }
            )
            logging.getLogger("ablation").info(
                "  %-28s cv=%.2f test=%.2f", name, rows[-1]["cv_rmse"], rows[-1]["test_rmse"]
            )

    results = pd.DataFrame(rows)
    full_cv = float(results.loc[results.run == "full", "cv_rmse"].iloc[0])
    results["cv_rmse_increase"] = (results.cv_rmse - full_cv).round(2)
    results = pd.concat(
        [results.iloc[:1], results.iloc[1:].sort_values("cv_rmse_increase", ascending=False)],
        ignore_index=True,
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(reports_dir / "ablation_experiment.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default="calendar_temp_trend")
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    results = run_ablation(feature_set=args.feature_set, cv_splits=args.cv_splits)
    print("\nBiggest cv_rmse_increase = most important feature or group")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
