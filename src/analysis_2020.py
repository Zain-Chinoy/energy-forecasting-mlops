"""Why does the error jump in 2020? Month-by-month errors plus an input-drift check.

The model is trained on data up to June 2019. From March 2020 national demand dropped about
12% (COVID-19 lockdown). This script separates two possible causes:

* **input drift**: the weather / calendar inputs look different from training, or
* **concept drift**: inputs look normal but demand behaves differently.

It fits the chosen model on the training period, reports RMSE and bias for every month of
the test period (Jul-Dec 2019) and of 2020 (Jan-Jun), compares the 2020 inputs with the
training inputs, and logs everything to MLflow (stage = ``drift_analysis``).

Usage:
    python -m src.prepare_data
    python -m src.analysis_2020 [--feature-set calendar_temp_trend]
"""

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd

from src import config
from src.drift import drift_report
from src.experiment_trend import tuned_params
from src.train import build_model, regression_metrics, setup_mlflow

MODEL_TYPE = "hist_gradient_boosting"


def monthly_errors(frame: pd.DataFrame, prediction, target: str = config.TARGET) -> pd.DataFrame:
    """RMSE, MAPE and bias per calendar month. ``bias`` = mean(actual - predicted) in MWh."""
    data = pd.DataFrame(
        {
            "month": pd.to_datetime(frame[config.DATETIME_COL]).dt.strftime("%Y-%m"),
            "actual": frame[target].to_numpy(),
            "predicted": pd.Series(prediction).to_numpy(),
        }
    )
    rows = []
    for month, grp in data.groupby("month"):
        err = grp.actual - grp.predicted
        rows.append(
            {
                "month": month,
                "rows": len(grp),
                "mean_actual_mwh": round(float(grp.actual.mean()), 1),
                "rmse": round(float((err**2).mean() ** 0.5), 2),
                "mape_pct": round(float((err.abs() / grp.actual).mean() * 100), 2),
                "bias_mwh": round(float(err.mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def run_analysis(
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    tracking_uri: str = config.MLFLOW_TRACKING_URI,
    artifact_root: str = config.MLFLOW_ARTIFACT_ROOT,
    feature_set: str = "calendar_temp_trend",
    model_type: str = MODEL_TYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parse = [config.DATETIME_COL]
    train = pd.read_csv(processed_dir / "train.csv", parse_dates=parse)
    test = pd.read_csv(processed_dir / "test.csv", parse_dates=parse)
    shift = pd.read_csv(processed_dir / "shift_2020.csv", parse_dates=parse)
    features = config.FEATURE_SETS[feature_set]

    params = tuned_params(model_type)
    model = build_model(model_type, features, params).fit(train[features], train[config.TARGET])
    pred_test, pred_shift = model.predict(test[features]), model.predict(shift[features])

    months = pd.concat(
        [
            monthly_errors(test, pred_test).assign(period="test 2019"),
            monthly_errors(shift, pred_shift).assign(period="shift 2020"),
        ],
        ignore_index=True,
    )
    # Inputs without the trend column: the trend moves by construction (time passes).
    input_cols = [c for c in features if c != config.TREND_COL]
    inputs = pd.DataFrame(drift_report(train, shift, input_cols))

    setup_mlflow(tracking_uri, artifact_root)
    with mlflow.start_run(run_name=f"drift_analysis_2020__{model_type}"):
        mlflow.set_tags(
            {
                "stage": "drift_analysis",
                "model_type": model_type,
                "feature_set": feature_set,
                "owner": config.MLFLOW_OWNER,
            }
        )
        mlflow.log_params({"model_type": model_type, "feature_set": feature_set, **params})
        mlflow.log_metrics(
            {
                **regression_metrics(test[config.TARGET], pred_test, "test_"),
                **regression_metrics(shift[config.TARGET], pred_shift, "shift2020_"),
            }
        )
        for row in months.itertuples():
            key = row.month.replace("-", "_")
            mlflow.log_metrics({f"rmse_{key}": row.rmse, f"bias_{key}": row.bias_mwh})
        mlflow.log_metric("inputs_with_alert", int((inputs.status == "alert").sum()))
        mlflow.log_metric("inputs_with_warning", int((inputs.status == "warning").sum()))
        reports_dir.mkdir(parents=True, exist_ok=True)
        months.to_csv(reports_dir / "drift_2020_monthly.csv", index=False)
        inputs.to_csv(reports_dir / "drift_2020_inputs.csv", index=False)
        mlflow.log_artifact(str(reports_dir / "drift_2020_monthly.csv"), artifact_path="reports")
        mlflow.log_artifact(str(reports_dir / "drift_2020_inputs.csv"), artifact_path="reports")
    return months, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", default="calendar_temp_trend")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    months, inputs = run_analysis(feature_set=args.feature_set)
    print("\nMonth-by-month error (bias = actual - predicted; negative = demand below forecast)")
    print(months.to_string(index=False))
    print("\nInput drift, 2020 vs training period")
    print(inputs.to_string(index=False))


if __name__ == "__main__":
    main()
