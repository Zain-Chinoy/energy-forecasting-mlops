import pandas as pd
import pytest

from src import config
from src.analysis_2020 import monthly_errors, run_analysis
from tests.test_train import synthetic


def test_monthly_errors_rmse_and_bias_sign():
    frame = pd.DataFrame(
        {
            config.DATETIME_COL: pd.to_datetime(
                ["2020-03-01 00:00", "2020-03-01 01:00", "2020-04-01 00:00"]
            ),
            config.TARGET: [100.0, 100.0, 50.0],
        }
    )
    out = monthly_errors(frame, [110.0, 90.0, 60.0])
    assert list(out.month) == ["2020-03", "2020-04"]
    assert out.loc[0, "rmse"] == pytest.approx(10.0)
    assert out.loc[0, "bias_mwh"] == 0  # +10 and -10 cancel
    assert out.loc[1, "bias_mwh"] == -10  # actual below forecast -> negative


def test_analysis_runs_and_writes_reports(tmp_path):
    for name, start, hours in (
        ("train", "2019-01-01", 24 * 40),
        ("test", "2019-03-01", 24 * 40),
        ("shift_2020", "2020-01-01", 24 * 40),
    ):
        synthetic(hours, start).to_csv(tmp_path / f"{name}.csv", index=False)
    months, inputs = run_analysis(
        processed_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_root=(tmp_path / "art").as_uri(),
        model_type="linear_regression",
    )
    assert set(months.period) == {"test 2019", "shift 2020"}
    assert config.TREND_COL not in set(inputs.feature)  # trend moves by construction
    assert (tmp_path / "reports" / "drift_2020_monthly.csv").exists()
    assert (tmp_path / "reports" / "drift_2020_inputs.csv").exists()
