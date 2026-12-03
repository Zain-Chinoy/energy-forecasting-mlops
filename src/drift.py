"""Simple, explainable drift measures: has the data moved away from the training data?

For every feature we compare a *current* sample with a *reference* sample (training data):

* ``shift_sd``: how far the mean moved, in training standard deviations;
* ``out_of_range_pct``: share of current values outside the training min..max.

A status is derived from both: ``ok``, ``warning`` or ``alert``. These two numbers are easy
to explain in a demo and work with small samples, which is why they are used instead of
heavier tests. Only numpy and pandas are needed.
"""

import threading
from collections import deque

import numpy as np
import pandas as pd

SHIFT_WARN, SHIFT_ALERT = 0.5, 1.0  # standard deviations
RANGE_WARN, RANGE_ALERT = 20.0, 50.0  # percent of values outside the training range
SEVERITY = {"ok": 0, "warning": 1, "alert": 2}


def standardized_shift(reference: pd.Series, current: pd.Series) -> float:
    """(mean(current) - mean(reference)) / std(reference); 0 when nothing moved."""
    std = float(reference.std(ddof=0))
    diff = float(current.mean() - reference.mean())
    if std == 0:
        return 0.0 if diff == 0 else float(np.sign(diff)) * 99.0
    return diff / std


def out_of_range_pct(reference: pd.Series, current: pd.Series) -> float:
    """Percent of current values below the reference minimum or above its maximum."""
    outside = (current < reference.min()) | (current > reference.max())
    return float(100.0 * outside.mean())


def feature_status(shift_sd: float, out_pct: float) -> str:
    if abs(shift_sd) >= SHIFT_ALERT or out_pct >= RANGE_ALERT:
        return "alert"
    if abs(shift_sd) >= SHIFT_WARN or out_pct >= RANGE_WARN:
        return "warning"
    return "ok"


def drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str] | None = None
) -> list[dict]:
    """One row per feature, most drifted first."""
    rows = []
    for feature in features or list(reference.columns):
        shift = standardized_shift(reference[feature], current[feature])
        out_pct = out_of_range_pct(reference[feature], current[feature])
        rows.append(
            {
                "feature": feature,
                "reference_mean": round(float(reference[feature].mean()), 4),
                "current_mean": round(float(current[feature].mean()), 4),
                "shift_sd": round(shift, 3),
                "out_of_range_pct": round(out_pct, 1),
                "status": feature_status(shift, out_pct),
            }
        )
    return sorted(rows, key=lambda r: (-SEVERITY[r["status"]], -abs(r["shift_sd"])))


def overall_status(report: list[dict]) -> str:
    """The worst status of any feature (``ok`` for an empty report)."""
    return max((r["status"] for r in report), key=SEVERITY.__getitem__, default="ok")


MIN_REQUESTS = 30  # below this many recent requests the statistics are too noisy to report
WINDOW_SIZE = 500


class RecentRequests:
    """Thread-safe window with the model-feature rows of the most recent requests."""

    def __init__(self, features: list[str], maxlen: int = WINDOW_SIZE) -> None:
        self.features = list(features)
        self.maxlen = maxlen
        self._rows: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, row: dict) -> None:
        with self._lock:
            self._rows.append({f: float(row[f]) for f in self.features})

    def frame(self) -> pd.DataFrame:
        with self._lock:
            rows = list(self._rows)
        return pd.DataFrame(rows, columns=self.features)

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)


def live_drift(
    reference: pd.DataFrame, recent: RecentRequests, min_requests: int = MIN_REQUESTS
) -> dict:
    """Compare recent requests with the training sample. Used by ``GET /drift``."""
    n_recent = len(recent)
    base = {
        "n_recent": n_recent,
        "min_requests": min_requests,
        "window_size": recent.maxlen,
        "reference_rows": len(reference),
    }
    if n_recent < min_requests:
        return {**base, "status": "insufficient_data", "features": []}
    report = drift_report(reference, recent.frame(), recent.features)
    return {**base, "status": overall_status(report), "features": report}
