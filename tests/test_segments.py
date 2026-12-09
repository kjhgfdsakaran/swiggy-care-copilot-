import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.segments as segments


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def segmentation():
    orders = pd.read_csv(ROOT / "data/processed/orders_features.csv")
    return orders, segments.segment_customers(orders)


def test_customer_assignments_and_order_preservation(segmentation):
    orders, (customers, orders_model, metrics, artifact) = segmentation
    assert len(customers) == orders.customer_id.nunique() == 1048
    assert customers.customer_id.is_unique
    assert customers.segment.notna().all() and orders_model.segment.notna().all()
    assert customers.segment.nunique() == artifact["kmeans"].n_clusters
    assert len(orders_model) == 4000
    pd.testing.assert_frame_equal(orders_model[orders.columns], orders)
    assert (orders_model.groupby("customer_id").segment.nunique() == 1).all()
    assert metrics.index.tolist() == [2, 3, 4, 5, 6]
    assert metrics.Inertia.is_monotonic_decreasing
    assert metrics.Silhouette.between(-1, 1).all()
    assert artifact["features"] == segments.CLUSTER_FEATURES
    assert "refund_requested" not in artifact["scaler"].feature_names_in_
    assert artifact["scaler"].n_samples_seen_ == len(customers)


def test_profiles_use_unique_customers_and_order_refund_rates(segmentation):
    orders, (customers, orders_model, _, _) = segmentation
    profiles = segments.segment_profiles(customers, orders_model)
    assert profiles.customers.sum() == len(customers)
    for name, profile in profiles.iterrows():
        customer_ids = customers.loc[customers.segment == name, "customer_id"]
        rows = orders[orders.customer_id.isin(customer_ids)]
        unique = rows.drop_duplicates("customer_id")
        assert profile.mean_orders_last_90d == pytest.approx(unique.orders_last_90d.mean())
        assert profile.mean_avg_order_value_inr == pytest.approx(unique.avg_order_value_inr.mean())
        assert profile.mean_customer_tenure_days == pytest.approx(unique.customer_tenure_days.mean())
        assert profile.order_refund_percentage == pytest.approx(rows.refund_requested.mean() * 100)


def test_segmenter_saved_loaded_and_report_preserved(segmentation, tmp_path, monkeypatch):
    orders, _ = segmentation
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "docs").mkdir()
    orders.to_csv(tmp_path / "data/processed/orders_features.csv", index=False)
    report_path = tmp_path / "docs/modelling_report.md"
    note = "## Reviewer Notes\n\nPreserve this note.\n"
    report_path.write_text("# Modelling report\n\n" + note, encoding="utf-8")
    monkeypatch.setattr(segments, "__file__", str(tmp_path / "src/segments.py"))
    segments.main()
    customers = pd.read_csv(tmp_path / "data/processed/customer_segments.csv")
    with (tmp_path / "models/segmenter.pkl").open("rb") as file:
        artifact = pickle.load(file)
    predicted = artifact["kmeans"].predict(artifact["scaler"].transform(customers[artifact["features"]]))
    np.testing.assert_array_equal(predicted, customers.segment_id)
    first_report = report_path.read_text(encoding="utf-8")
    first_orders = (tmp_path / "data/processed/orders_model.csv").read_bytes()
    segments.main()
    assert note in first_report
    assert report_path.read_text(encoding="utf-8") == first_report
    assert (tmp_path / "data/processed/orders_model.csv").read_bytes() == first_orders
