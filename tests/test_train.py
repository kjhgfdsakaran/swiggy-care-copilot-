import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train import MODEL_FEATURES, prepare_dataset, split_dataset, write_split_report


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset():
    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        segmenter = pickle.load(file)
    return orders, segmenter["segment_categories"]


def test_explicit_inputs_target_metadata_and_segment_encoding(dataset):
    orders, categories = dataset
    before = orders.copy(deep=True)
    features, target, metadata = prepare_dataset(orders, categories)
    encoded = [f"segment_{name}" for name in categories]
    assert features.columns.tolist() == MODEL_FEATURES + encoded
    assert not {"order_id", "customer_id", "refund_requested", "order_date", "city_tier",
                "segment", "membership_level", "weather", "payment_mode", "cuisine_category",
                "distance_band", "city"} & set(features.columns)
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes)
    assert np.isfinite(features).all().all()
    assert (features[encoded].sum(axis=1) == 1).all()
    pd.testing.assert_series_equal(target, orders.refund_requested)
    pd.testing.assert_frame_equal(metadata, orders[["order_id", "customer_id", "city_tier"]])
    single, _, _ = prepare_dataset(orders.iloc[[123]], categories)
    pd.testing.assert_frame_equal(single, features.iloc[[123]])
    pd.testing.assert_frame_equal(orders, before)


def test_stratified_split_is_disjoint_complete_and_reproducible(dataset):
    orders, categories = dataset
    features, target, metadata = prepare_dataset(orders, categories)
    split = split_dataset(features, target)
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 3200 and len(X_test) == 800
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_train.index) | set(X_test.index) == set(orders.index)
    assert y_train.value_counts().to_dict() == {0: 2858, 1: 342}
    assert y_test.value_counts().to_dict() == {0: 715, 1: 85}
    pd.testing.assert_index_equal(X_train.index, y_train.index)
    pd.testing.assert_index_equal(X_test.index, y_test.index)
    assert set(metadata.loc[X_train.index, "order_id"]).isdisjoint(metadata.loc[X_test.index, "order_id"])
    pd.testing.assert_series_equal(metadata.loc[X_test.index, "city_tier"], orders.loc[X_test.index, "city_tier"])
    repeated = split_dataset(features, target)
    for first, second in zip(split, repeated):
        if isinstance(first, pd.DataFrame):
            pd.testing.assert_frame_equal(first, second)
        else:
            pd.testing.assert_series_equal(first, second)


def test_split_report_preserves_existing_sections(dataset, tmp_path):
    orders, categories = dataset
    features, target, _ = prepare_dataset(orders, categories)
    split = split_dataset(features, target)
    report_path = tmp_path / "modelling_report.md"
    existing = "# Modelling report\n\n## Customer Segmentation\n\nKeep segmentation.\n\n## Reviewer Notes\n\nKeep notes.\n"
    report_path.write_text(existing, encoding="utf-8")
    write_split_report(*split, report_path)
    first = report_path.read_text(encoding="utf-8")
    write_split_report(*split, report_path)
    assert first.startswith(existing)
    assert report_path.read_text(encoding="utf-8") == first
    assert first.count("## Train-Test Split\n") == 1
