import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import predict
from src.train import evaluate_model, prepare_dataset, split_dataset, write_model_registry


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def orders():
    return pd.read_csv(ROOT / "data/processed/orders_clean.csv")


def test_versions_and_prediction_feature_order(orders):
    for version in ["v1", "v2"]:
        model = predict.load_model(version)
        assert len(model.feature_names_in_) == 36
    with pytest.raises(ValueError, match="version"):
        predict.load_model("v3")
    sample = orders.iloc[[14, 3, 207]].drop(columns="refund_requested")
    before = sample.copy(deep=True)
    model = predict.load_model("v2")
    features = predict.prepare_prediction_features(sample, model)
    modelling_orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    segments, categories = predict.load_customer_segments()
    expected, _, _ = prepare_dataset(modelling_orders, categories)
    pd.testing.assert_frame_equal(features, expected.loc[sample.index], check_dtype=False)
    pd.testing.assert_frame_equal(sample, before)
    for index, row in sample.iterrows():
        assert features.loc[index, f"segment_{segments.loc[row.customer_id]}"] == 1
    assert features.columns.tolist() == model.feature_names_in_.tolist()


def test_batch_and_single_agree_without_target_and_preserve_order(orders, tmp_path):
    sample = orders.sample(30, random_state=42).reset_index(drop=True)
    input_path, output_path = tmp_path / "input.csv", tmp_path / "output.csv"
    sample.drop(columns="refund_requested").to_csv(input_path, index=False)
    results = predict.predict_batch(input_path, output_path)
    single = np.array([predict.predict_one(row) for row in sample.drop(columns="refund_requested").to_dict("records")])
    np.testing.assert_allclose(single, results.refund_probability, atol=1e-9, rtol=0)
    assert results.refund_probability.between(0, 1).all()
    assert results.order_id.tolist() == sample.order_id.tolist()
    assert pd.api.types.is_bool_dtype(results.is_risky)
    np.testing.assert_array_equal(results.is_risky, results.refund_probability >= predict.RISK_THRESHOLD)
    sample.to_csv(input_path, index=False)
    pd.testing.assert_frame_equal(predict.predict_batch(input_path, output_path), results)
    assert isinstance(predict.predict_one(sample.iloc[0].to_dict()), float)
    assert pd.read_csv(output_path).order_id.tolist() == sample.order_id.tolist()
    with pytest.raises(ValueError, match="overwrite"):
        predict.predict_batch(input_path, input_path)


@pytest.mark.parametrize("field,value", [
    ("customer_id", "unknown"), ("payment_mode", "unsupported"), ("promised_eta_min", 0),
    ("restaurant_rating", np.inf), ("customer_age", np.nan), ("order_hour", 25),
    ("is_high_value_order", "False"), ("actual_delivery_min", -1), ("order_date", "not a date"),
])
def test_invalid_orders_are_rejected(orders, field, value):
    order = orders.iloc[0].to_dict()
    order[field] = value
    with pytest.raises(ValueError):
        predict.predict_one(order)


def test_missing_fields_and_invalid_order_container(orders):
    order = orders.iloc[0].to_dict()
    del order["items_count"]
    with pytest.raises(ValueError, match="items_count"):
        predict.predict_one(order)
    with pytest.raises(ValueError, match="dictionary"):
        predict.predict_one([])


def test_registry_matches_loaded_metrics_and_preserves_notes(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "docs").mkdir()
    for name in ["model_v1.pkl", "model_v2.pkl", "training_metadata.json"]:
        shutil.copyfile(ROOT / "models" / name, tmp_path / "models" / name)
    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    X, y, _ = prepare_dataset(orders, categories)
    _, X_test, _, y_test = split_dataset(X, y)
    path = tmp_path / "docs/modelling_report.md"
    note = "# Modelling report\n\n## Notes\n\nKeep this.\n"
    path.write_text(note, encoding="utf-8")
    registry = write_model_registry(tmp_path, X_test, y_test)
    provenance = json.loads((tmp_path / "models/training_metadata.json").read_text())
    for _, row in registry.iterrows():
        metrics, _ = evaluate_model(predict.load_model(row.Version), X_test, y_test)
        assert row["Test F1"] == metrics["F1"]
        assert row["Test ROC AUC"] == metrics["ROC AUC"]
        assert row["Training date"] == provenance[row.Version]["training_date"]
    first = path.read_text(encoding="utf-8")
    write_model_registry(tmp_path, X_test, y_test)
    assert path.read_text(encoding="utf-8") == first
    assert first.startswith(note)
