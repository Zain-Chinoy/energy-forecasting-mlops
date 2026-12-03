import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from src import config
from src.train import BASELINE, MODEL_SPECS, TRAINABLE_MODELS, build_model, run_training, top_models
from tests.test_train import synthetic


def _results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model_type": [BASELINE, "ridge", "ridge", "extra_trees", "random_forest"],
            "feature_set": ["none", "a", "b", "a", "a"],
            "cv_rmse_mean": [200.0, 90.0, 80.0, 85.0, 120.0],
        }
    )


def test_top_models_are_distinct_sorted_and_skip_baseline():
    top = top_models(_results(), 2)
    assert list(top.model_type) == ["ridge", "extra_trees"]
    assert top.iloc[0].feature_set == "b"  # the better ridge row wins
    assert BASELINE not in set(top_models(_results(), 10).model_type)


def test_top_models_k_is_at_least_one():
    assert len(top_models(_results(), 0)) == 1


def test_new_model_types_are_registered():
    assert {"ridge", "extra_trees"} <= set(TRAINABLE_MODELS)
    assert {"ridge", "extra_trees"} <= set(MODEL_SPECS)
    features = config.FEATURE_SETS["calendar_temp"]
    assert isinstance(build_model("ridge", features).named_steps["model"], Ridge)
    assert isinstance(build_model("extra_trees", features), ExtraTreesRegressor)


def test_ridge_alpha_is_passed_through():
    model = build_model("ridge", config.FEATURE_SETS["calendar_temp"], {"alpha": 123.0})
    assert model.named_steps["model"].alpha == 123.0


@pytest.mark.parametrize("model_type", ["ridge", "extra_trees"])
def test_search_space_keys_are_real_estimator_parameters(model_type):
    estimator = build_model(model_type, config.FEATURE_SETS["calendar_temp"])
    estimator = estimator.named_steps["model"] if model_type == "ridge" else estimator
    assert set(MODEL_SPECS[model_type]["search_space"]) <= set(estimator.get_params())


def test_quick_training_writes_search_results_with_model_type(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    synthetic(24 * 40, "2019-01-01").to_csv(processed / "train.csv", index=False)
    synthetic(24 * 10, "2019-02-10").to_csv(processed / "test.csv", index=False)
    run_training(
        processed_dir=processed,
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        artifact_root=(tmp_path / "artifacts").as_uri(),
        quick=True,
        register=False,
        search_top_k=2,
    )
    search = pd.read_csv(tmp_path / "reports" / "search_results.csv")
    assert {"model_type", "feature_set", "params", "cv_rmse_mean"} <= set(search.columns)
    assert len(search) > 0
