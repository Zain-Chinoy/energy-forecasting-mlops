import xml.etree.ElementTree as ET

from src.chart import contributions_svg

RESULT = {
    "prediction_mwh": 1501.66,
    "baseline_mwh": 1200.0,
    "method": "shapley_exact",
    "contributions": [
        {"feature": "hour", "value": 14, "contribution_mwh": 250.5},
        {"feature": "T2M_toc", "value": 30.1, "contribution_mwh": 80.2},
        {"feature": "is_weekend", "value": 0, "contribution_mwh": -29.0},
    ],
}


def test_svg_is_valid_xml_with_one_bar_per_feature():
    root = ET.fromstring(contributions_svg(RESULT))
    ns = "{http://www.w3.org/2000/svg}"
    assert root.tag == f"{ns}svg"
    bars = [r for r in root.iter(f"{ns}rect") if r.get("fill") in ("#2166ac", "#d6604d")]
    assert len(bars) == 3 + 2  # three features plus two legend swatches


def test_svg_shows_labels_signs_and_totals():
    svg = contributions_svg(RESULT)
    assert "hour = 14" in svg
    assert "+250.5" in svg
    assert "&#8722;29.0" in svg  # minus sign for the negative contribution
    assert "1,501.7 MWh" in svg


def test_svg_escapes_feature_names():
    evil = {**RESULT, "contributions": [{"feature": "<b>&", "value": 1, "contribution_mwh": 1}]}
    ET.fromstring(contributions_svg(evil))  # raises if the markup is broken


def test_svg_handles_all_zero_contributions():
    zero = {**RESULT, "contributions": [{"feature": "a", "value": 1, "contribution_mwh": 0}]}
    ET.fromstring(contributions_svg(zero))
