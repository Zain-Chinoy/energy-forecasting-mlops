import pytest

from src import config
from src.experiment_trend import BASE_SET, TREND_SET, run_trend_experiment, tuned_params
from tests.test_train import synthetic


def test_trend_feature_set_is_base_plus_trend():
    base, trend = config.FEATURE_SETS[BASE_SET], config.FEATURE_SETS[TREND_SET]
    assert set(trend) - set(base) == {config.TREND_COL}
    assert set(base) <= set(trend)


def test_tuned_params_missing_meta_file(tmp_path):
    assert tuned_params("hist_gradient_boosting", tmp_path / "nope.json") == {}


def test_experiment_requires_trend_column(tmp_path):
    df = synthetic(50, "2019-01-01").drop(columns=[config.TREND_COL])
    for name in ("train", "test", "shift_2020"):
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    with pytest.raises(ValueError, match="prepare_data"):
        run_trend_experiment(processed_dir=tmp_path, reports_dir=tmp_path)


def test_experiment_runs_and_logs(tmp_path):
    train = synthetic(24 * 40, "2019-01-01")
    test = synthetic(24 * 5, "2019-03-01")
    shift = synthetic(24 * 5, "2020-01-01")
    for name, frame in (("train", train), ("test", test), ("shift_2020", shift)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    results = run_trend_experiment(
        processed_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_root=(tmp_path / "art").as_uri(),
        cv_splits=2,
        cv_test_days=3,
        model_types=["linear_regression"],
    )
    assert set(results.feature_set) == {BASE_SET, TREND_SET}
    assert (tmp_path / "reports" / "trend_experiment.csv").exists()
