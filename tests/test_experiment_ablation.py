from src import config
from src.experiment_ablation import ablation_plan, run_ablation
from tests.test_train import synthetic


def test_plan_starts_with_full_then_one_drop_per_feature_then_groups():
    features = config.FEATURE_SETS["calendar_temp_trend"]
    plan = ablation_plan(features)
    assert plan[0] == ("full", "none", features)
    singles = [p for p in plan if p[0].startswith("drop_") and not p[0].startswith("drop_group")]
    assert len(singles) == len(features)
    for _, removed, remaining in singles:
        assert removed not in remaining and len(remaining) == len(features) - 1
    groups = {p[1] for p in plan if p[0].startswith("drop_group_")}
    assert groups == {"calendar", "temperature", "trend"}


def test_plan_skips_groups_that_are_absent_or_would_remove_everything():
    plan = ablation_plan(["hour", "month"])  # no temperature or trend columns
    names = [p[0] for p in plan]
    assert "drop_group_temperature" not in names and "drop_group_trend" not in names
    assert "drop_group_calendar" not in names  # would leave no features


def test_ablation_runs_and_ranks(tmp_path):
    for name, start, hours in (
        ("train", "2019-01-01", 24 * 40),
        ("test", "2019-03-01", 24 * 10),
        ("shift_2020", "2020-01-01", 24 * 10),
    ):
        synthetic(hours, start).to_csv(tmp_path / f"{name}.csv", index=False)
    results = run_ablation(
        processed_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_root=(tmp_path / "art").as_uri(),
        model_type="linear_regression",
        cv_splits=2,
        cv_test_days=3,
    )
    assert results.iloc[0].run == "full" and results.iloc[0].cv_rmse_increase == 0
    assert (tmp_path / "reports" / "ablation_experiment.csv").exists()
    rest = results.iloc[1:].cv_rmse_increase.tolist()
    assert rest == sorted(rest, reverse=True)
