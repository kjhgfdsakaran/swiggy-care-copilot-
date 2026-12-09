import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train import MODEL_FEATURES, prepare_dataset, split_dataset, write_split_report
from src.train import evaluate_model, train_model, write_evaluation_report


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


@pytest.fixture(scope="module")
def fitted_model(dataset):
    orders, categories = dataset
    features, target, _ = prepare_dataset(orders, categories)
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    model = train_model(X_train, y_train)
    return model, features, X_train, X_test, y_train, y_test


def test_scaler_fits_only_training_rows_and_logistic_converges(fitted_model):
    model, features, X_train, _, _, _ = fitted_model
    scaler = model.named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(X_train) == 3200
    np.testing.assert_allclose(scaler.mean_, X_train.mean().to_numpy(dtype=float))
    np.testing.assert_allclose(scaler.var_, X_train.var(ddof=0).to_numpy(dtype=float))
    assert not np.allclose(scaler.mean_, features.mean().to_numpy(dtype=float))
    classifier = model.named_steps["classifier"]
    assert classifier.random_state == 42
    assert classifier.n_iter_.max() < classifier.max_iter


def test_prediction_probabilities_and_evaluation_metrics(fitted_model):
    model, _, _, X_test, _, y_test = fitted_model
    probabilities = model.predict_proba(X_test)
    assert probabilities.shape == (800, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    metrics, matrix = evaluate_model(model, X_test, y_test)
    assert set(metrics) == {"Accuracy", "Precision", "Recall", "F1", "ROC AUC"}
    assert all(0 <= value <= 1 for value in metrics.values())
    predictions = model.predict(X_test)
    expected = [[int(((y_test == actual) & (predictions == predicted)).sum())
                 for predicted in [0, 1]] for actual in [0, 1]]
    np.testing.assert_array_equal(matrix.to_numpy(), expected)
    assert matrix.to_numpy().sum() == len(y_test)
    true_positive = expected[1][1]
    assert metrics["Recall"] == pytest.approx(true_positive / int(y_test.sum()))
    assert metrics["Accuracy"] == pytest.approx((expected[0][0] + true_positive) / len(y_test))


def test_generic_training_and_evaluation_support_another_classifier(dataset):
    from sklearn.dummy import DummyClassifier

    orders, categories = dataset
    features, target, _ = prepare_dataset(orders, categories)
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    model = train_model(X_train, y_train, DummyClassifier(strategy="constant", constant=0))
    metrics, matrix = evaluate_model(model, X_test, y_test)
    assert metrics["Accuracy"] == pytest.approx((y_test == 0).mean())
    assert metrics["Recall"] == metrics["F1"] == 0
    assert matrix.iloc[1, 0] == y_test.sum()


def test_evaluation_report_preserves_previous_sections(fitted_model, tmp_path):
    model, _, _, X_test, _, y_test = fitted_model
    metrics, matrix = evaluate_model(model, X_test, y_test)
    report_path = tmp_path / "modelling_report.md"
    original = "# Modelling report\n\n## Train-Test Split\n\nKeep the shared split.\n"
    report_path.write_text(original, encoding="utf-8")
    write_evaluation_report((y_test == 0).mean(), model, metrics, matrix, report_path)
    first = report_path.read_text(encoding="utf-8")
    write_evaluation_report((y_test == 0).mean(), model, metrics, matrix, report_path)
    assert first.startswith(original)
    assert report_path.read_text(encoding="utf-8") == first
