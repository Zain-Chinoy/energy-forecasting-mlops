"""The MLflow target is local by default and switchable to a shared server via env vars."""

import importlib

from src import config, train


def test_is_remote():
    assert not train.is_remote("sqlite:///mlflow.db")
    assert not train.is_remote("file:///tmp/mlruns")
    assert train.is_remote("databricks")
    assert train.is_remote("https://mlflow.example.com")


def test_env_switches_to_shared_server(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "databricks")
    monkeypatch.setenv("MLFLOW_OWNER", "areeba")
    try:
        cfg = importlib.reload(config)
        assert cfg.MLFLOW_TRACKING_URI == "databricks"
        assert cfg.MLFLOW_EXPERIMENT == "/Shared/energy-forecasting"
        assert cfg.MLFLOW_OWNER == "areeba"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_default_is_local_sqlite(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    try:
        cfg = importlib.reload(config)
        assert cfg.MLFLOW_TRACKING_URI.startswith("sqlite:")
        assert cfg.MLFLOW_EXPERIMENT == "energy-demand-forecasting"
    finally:
        importlib.reload(config)
