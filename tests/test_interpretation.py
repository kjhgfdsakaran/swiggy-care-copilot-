import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

from src.train import (
    interpret_random_forest,
    prepare_dataset,
    split_dataset,
    train_model,
    train_regularized_logistic_models,
    write_interpretation_report,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def interpretation_data():
    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    features, target, _ = prepare_dataset(orders, categories)
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    fitted_reg, reg_summary, l1_zero_features = train_regularized_logistic_models(X_train, y_train)
    rf = train_model(
        X_train,
        y_train,
        RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=1),
    )
    oob_score, top_importance, all_permutation = interpret_random_forest(rf, X_test, y_test)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "fitted_reg": fitted_reg,
        "reg_summary": reg_summary,
        "l1_zero_features": l1_zero_features,
        "rf": rf,
        "oob_score": oob_score,
        "top_importance": top_importance,
        "all_permutation": all_permutation,
    }


def test_l1_and_l2_regularization_fit_and_zero_coefficients(interpretation_data):
    X_train = interpretation_data["X_train"]
    fitted = interpretation_data["fitted_reg"]
    summary = interpretation_data["reg_summary"]
    l1_zero_features = interpretation_data["l1_zero_features"]

    assert list(fitted) == ["L1", "L2"]
    assert summary.loc["L1", "Solver"] == summary.loc["L2", "Solver"] == "liblinear"
    assert summary.loc["L1", "C"] == summary.loc["L2", "C"] == 1.0
    assert summary.loc["L1", "Total coefficients"] == summary.loc["L2", "Total coefficients"] == X_train.shape[1]

    for label, expected_l1_ratio in [("L1", 1.0), ("L2", 0.0)]:
        pipeline = fitted[label]
        scaler = pipeline.named_steps["scaler"]
        classifier = pipeline.named_steps["classifier"]
        assert scaler.n_samples_seen_ == len(X_train) == 3200
        np.testing.assert_allclose(scaler.mean_, X_train.mean().to_numpy(dtype=float))
        assert classifier.l1_ratio == expected_l1_ratio
        assert classifier.C == 1.0
        assert classifier.random_state == 42
        coefs = classifier.coef_.ravel()
        zero_cols = X_train.columns[coefs == 0].tolist()
        assert summary.loc[label, "Zero coefficients"] == len(zero_cols)
        if label == "L1":
            assert zero_cols == l1_zero_features
            assert len(zero_cols) > 0
        else:
            assert zero_cols == []


def test_random_forest_oob_impurity_and_permutation_importance(interpretation_data):
    X_test = interpretation_data["X_test"]
    y_test = interpretation_data["y_test"]
    rf = interpretation_data["rf"]
    oob_score = interpretation_data["oob_score"]
    top_importance = interpretation_data["top_importance"]
    all_permutation = interpretation_data["all_permutation"]

    assert oob_score == pytest.approx(rf.oob_score_)
    assert 0 <= oob_score <= 1

    expected_impurity = pd.Series(rf.feature_importances_, index=X_test.columns).sort_values(ascending=False)
    assert len(top_importance) == 10
    assert top_importance.index.tolist() == expected_impurity.head(10).index.tolist()
    np.testing.assert_allclose(
        top_importance["Impurity importance"], expected_impurity.head(10).to_numpy()
    )

    expected_perm = permutation_importance(
        rf, X_test, y_test, scoring="roc_auc", random_state=42, n_repeats=10, n_jobs=1
    )
    perm_means = pd.Series(expected_perm.importances_mean, index=X_test.columns)
    perm_stds = pd.Series(expected_perm.importances_std, index=X_test.columns)
    np.testing.assert_allclose(
        top_importance["Permutation AUC mean"], perm_means.loc[top_importance.index]
    )
    np.testing.assert_allclose(
        top_importance["Permutation AUC std"], perm_stds.loc[top_importance.index]
    )
    assert (top_importance["Permutation AUC std"] >= 0).all()
    assert set(all_permutation.index) == set(X_test.columns)


def test_interpretation_report_preserves_existing_sections(interpretation_data, tmp_path):
    report_path = tmp_path / "modelling_report.md"
    previous = "# Modelling report\n\n## Cost-Based Decision Threshold\n\nKeep threshold.\n\n## Notes\n\nKeep notes.\n"
    report_path.write_text(previous, encoding="utf-8")
    write_interpretation_report(
        interpretation_data["reg_summary"],
        interpretation_data["l1_zero_features"],
        interpretation_data["oob_score"],
        interpretation_data["top_importance"],
        interpretation_data["all_permutation"],
        report_path,
    )
    first = report_path.read_text(encoding="utf-8")
    write_interpretation_report(
        interpretation_data["reg_summary"],
        interpretation_data["l1_zero_features"],
        interpretation_data["oob_score"],
        interpretation_data["top_importance"],
        interpretation_data["all_permutation"],
        report_path,
    )
    assert first.startswith(previous)
    assert report_path.read_text(encoding="utf-8") == first
    for heading in [
        "## L1 and L2 Regularization\n",
        "## Random Forest OOB Score\n",
        "## Feature Importance\n",
        "## Permutation Importance\n",
    ]:
        assert first.count(heading) == 1
