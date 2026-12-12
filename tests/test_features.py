from pathlib import Path

import pandas as pd
import pytest

import src.features as feature_module
from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


@pytest.fixture
def orders():
    return pd.read_csv(ROOT / "data/processed/orders_clean.csv")


def test_feature_shape_required_columns_and_missing_values(orders):
    features = build_features(orders)
    required = {
        "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
        "value_per_item", "distance_band", "membership_level_code",
    }
    encoded = {f"{column}_{value}" for column, values in EXPECTED_CATEGORIES.items()
               for value in values}
    assert features.shape == (4000, 44)
    assert set(features.columns) == set(orders.columns) | required | encoded
    assert features.columns.is_unique
    assert features.isna().sum().sum() == 0


@pytest.mark.parametrize("datetime_input", [False, True])
def test_calendar_features(orders, datetime_input):
    sample = orders.iloc[:4].copy()
    sample["order_date"] = ["2026-02-02", "2026-01-03", "2026-01-04", "2026-12-04"]
    if datetime_input:
        sample["order_date"] = pd.to_datetime(sample["order_date"])
    features = build_features(sample)
    assert pd.api.types.is_datetime64_any_dtype(features["order_date"])
    assert features["order_month"].tolist() == [2, 1, 1, 12]
    assert features["order_dayofweek"].tolist() == [0, 5, 6, 4]
    assert features["is_weekend"].dtype == bool
    assert features["is_weekend"].tolist() == [False, True, True, False]


def test_derived_features_preserve_negative_delays(orders):
    sample = orders.iloc[:3].copy()
    sample["actual_delivery_min"] = [24, 30, 45]
    sample["promised_eta_min"] = [30, 30, 30]
    sample["order_value_inr"] = [600, 250, 990]
    sample["items_count"] = [3, 2, 3]
    features = build_features(sample)
    assert features["delay_min"].tolist() == [-6, 0, 15]
    assert features["delay_ratio"].tolist() == pytest.approx([-0.2, 0, 0.5])
    assert features["value_per_item"].tolist() == pytest.approx([200, 125, 330])


def test_distance_boundaries(orders):
    sample = orders.iloc[:6].copy()
    sample["delivery_distance_km"] = [0, 3, 3.001, 6, 6.001, 1000]
    features = build_features(sample)
    assert features["distance_band"].tolist() == ["Short", "Short", "Medium", "Medium", "Long", "Long"]
    assert features["distance_band"].notna().all()


def test_membership_order(orders):
    sample = orders.iloc[:3].copy()
    sample["membership_level"] = ["Basic", "Silver", "Gold"]
    features = build_features(sample)
    assert features["membership_level_code"].tolist() == [0, 1, 2]


def test_one_hot_values_and_groups(orders):
    features = build_features(orders)
    for column, values in EXPECTED_CATEGORIES.items():
        encoded = features[[f"{column}_{value}" for value in values]]
        assert all(pd.api.types.is_integer_dtype(dtype) for dtype in encoded.dtypes)
        assert encoded.isin([0, 1]).all().all()
        assert (encoded.sum(axis=1) == 1).all()
        for value in values:
            expected = (orders[column] == value).astype(int).rename(f"{column}_{value}")
            pd.testing.assert_series_equal(features[f"{column}_{value}"], expected)


def test_original_columns_and_input_are_preserved(orders):
    before = orders.copy(deep=True)
    features = build_features(orders)
    pd.testing.assert_frame_equal(orders, before)
    original_columns = orders.columns.drop("order_date")
    pd.testing.assert_frame_equal(features[original_columns], orders[original_columns])
    pd.testing.assert_series_equal(features["order_date"], pd.to_datetime(orders["order_date"]))


def test_single_order_without_target_has_same_features(orders):
    sample = orders.iloc[[123]].drop(columns="refund_requested")
    before = sample.copy(deep=True)
    features = build_features(sample)
    full_features = build_features(orders).drop(columns="refund_requested")
    assert features.shape == (1, 43)
    assert "refund_requested" not in features.columns
    assert features.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(features, full_features.loc[sample.index])
    pd.testing.assert_frame_equal(sample, before)


def test_feature_command_saves_csv_and_preserves_report_on_reruns(orders, tmp_path, monkeypatch):
    input_path = tmp_path / "data/processed/orders_clean.csv"
    input_path.parent.mkdir(parents=True)
    orders.to_csv(input_path, index=False)
    report_path = tmp_path / "docs/data_audit.md"
    report_path.parent.mkdir()
    original_report = (ROOT / "docs/data_audit.md").read_text(encoding="utf-8")
    original_report = original_report.partition("\n## Feature Engineering\n")[0].rstrip() + "\n"
    report_path.write_text(original_report, encoding="utf-8")
    monkeypatch.setattr(feature_module, "__file__", str(tmp_path / "src/features.py"))

    feature_module.main()
    output_path = tmp_path / "data/processed/orders_features.csv"
    saved = pd.read_csv(output_path, parse_dates=["order_date"])
    expected = build_features(orders)
    expected["distance_band"] = expected["distance_band"].astype("str")
    pd.testing.assert_frame_equal(saved, expected, check_dtype=False)
    first_csv = output_path.read_bytes()
    first_report = report_path.read_text(encoding="utf-8")
    assert first_report.startswith(original_report)
    assert first_report.count("\n## Feature Engineering\n") == 1
    assert str(expected.shape) in first_report
    later_notes = "\n## Manual Review\n\nKeep these findings too.\n"
    report_path.write_text(first_report + later_notes, encoding="utf-8")

    feature_module.main()
    assert output_path.read_bytes() == first_csv
    assert report_path.read_text(encoding="utf-8") == first_report + later_notes


@pytest.mark.parametrize("column", ["membership_level", *EXPECTED_CATEGORIES])
@pytest.mark.parametrize("value", ["Unsupported", None])
def test_rejects_unsupported_or_missing_categories(orders, column, value):
    sample = orders.iloc[[0]].copy()
    sample[column] = value
    before = sample.copy(deep=True)
    with pytest.raises(ValueError, match=column):
        build_features(sample)
    pd.testing.assert_frame_equal(sample, before)


@pytest.mark.parametrize("column", ["actual_delivery_min", "promised_eta_min", "order_value_inr",
                                    "items_count", "delivery_distance_km"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "invalid"])
def test_rejects_nonfinite_or_nonnumeric_inputs(orders, column, value):
    sample = orders.iloc[[0]].copy()
    sample[column] = value
    with pytest.raises(ValueError, match=column):
        build_features(sample)


@pytest.mark.parametrize("column", ["promised_eta_min", "items_count"])
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_nonpositive_divisors(orders, column, value):
    sample = orders.iloc[[0]].copy()
    sample[column] = value
    with pytest.raises(ValueError, match=f"{column} must be positive"):
        build_features(sample)


def test_rejects_nonfinite_derived_results(orders):
    sample = orders.iloc[[0]].copy()
    sample["order_value_inr"] = 1e308
    sample["items_count"] = 1e-308
    with pytest.raises(ValueError, match="Derived features must be finite"):
        build_features(sample)
