import pandas as pd
import pytest

import src.eda as eda


def test_eda_distinguishes_outlier_flags_from_distinct_rows(tmp_path, monkeypatch):
    orders = pd.DataFrame({
        "order_value_inr": [100] * 8 + [1000],
        "delivery_distance_km": [1] * 8 + [10],
        "actual_delivery_min": [20] * 8 + [100],
        "restaurant_rating": [4] * 8 + [1],
        "refund_requested": [0] * 8 + [1],
        "city_tier": "Metro",
        "payment_mode": "UPI",
        "weather": "Clear",
    })
    raw_path = tmp_path / "data/raw/orders.csv"
    raw_path.parent.mkdir(parents=True)
    orders.to_csv(raw_path, index=False)
    report_path = tmp_path / "docs/eda_findings.md"
    report_path.parent.mkdir()
    monkeypatch.setattr(eda, "__file__", str(tmp_path / "src/eda.py"))

    eda.main()
    report = report_path.read_text(encoding="utf-8")
    assert "4 outlier flags across 1 distinct raw rows" in report
    assert "A row can be flagged in more than one column." in report


@pytest.mark.parametrize("values, explanation", [
    ([100] * 8 + [1000], "Positive skewness indicates a longer upper tail."),
    ([1000] * 8 + [100], "Negative skewness indicates a longer lower tail."),
    (list(range(9)), "Zero skewness indicates no directional skew in this summary."),
])
def test_skewness_explanation_follows_calculated_direction(values, explanation, tmp_path, monkeypatch):
    orders = pd.DataFrame({
        "order_value_inr": values,
        "delivery_distance_km": 1,
        "actual_delivery_min": 20,
        "restaurant_rating": 4,
        "refund_requested": [0] * 8 + [1],
        "city_tier": "Metro",
        "payment_mode": "UPI",
        "weather": "Clear",
    })
    monkeypatch.setattr(eda, "read_orders", lambda path: orders)
    monkeypatch.setattr(eda, "__file__", str(tmp_path / "src/eda.py"))
    (tmp_path / "docs").mkdir()
    eda.main()
    report = (tmp_path / "docs/eda_findings.md").read_text(encoding="utf-8")
    assert explanation in report
