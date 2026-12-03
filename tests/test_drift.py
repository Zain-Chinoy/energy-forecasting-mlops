import pandas as pd
import pytest

from src.drift import (
    drift_report,
    feature_status,
    out_of_range_pct,
    overall_status,
    standardized_shift,
)


def test_standardized_shift_is_in_reference_std_units():
    ref = pd.Series([0.0, 10.0] * 50)  # mean 5, std 5
    assert standardized_shift(ref, pd.Series([10.0] * 10)) == pytest.approx(1.0)
    assert standardized_shift(ref, pd.Series([0.0] * 10)) == pytest.approx(-1.0)
    assert standardized_shift(ref, ref) == 0


def test_standardized_shift_constant_reference():
    ref = pd.Series([3.0] * 10)
    assert standardized_shift(ref, pd.Series([3.0] * 5)) == 0
    assert standardized_shift(ref, pd.Series([4.0] * 5)) == 99.0


def test_out_of_range_pct():
    ref = pd.Series([1.0, 2.0, 3.0])
    assert out_of_range_pct(ref, pd.Series([0.0, 1.0, 2.0, 4.0])) == 50.0
    assert out_of_range_pct(ref, ref) == 0


@pytest.mark.parametrize(
    ("shift", "out_pct", "expected"),
    [(0.1, 0, "ok"), (0.6, 0, "warning"), (-1.2, 0, "alert"), (0, 25, "warning"), (0, 60, "alert")],
)
def test_feature_status(shift, out_pct, expected):
    assert feature_status(shift, out_pct) == expected


def test_report_orders_most_drifted_first_and_overall_status():
    ref = pd.DataFrame({"a": [0.0, 10.0] * 50, "b": [0.0, 10.0] * 50})
    cur = pd.DataFrame({"a": [5.0] * 20, "b": [10.0] * 20})  # b shifted by 1 sd
    report = drift_report(ref, cur)
    assert [r["feature"] for r in report] == ["b", "a"]
    assert report[0]["status"] == "alert"
    assert report[1]["status"] == "ok"
    assert overall_status(report) == "alert"
    assert overall_status([]) == "ok"
