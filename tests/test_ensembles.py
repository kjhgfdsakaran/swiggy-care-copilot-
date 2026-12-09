import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

import src.train as train


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ensemble_results():
    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    features, target, _ = train.prepare_dataset(orders, categories)
    split = train.split_dataset(features, target)
    X_train, X_test, y_train, y_test = split
    real_fit = train.train_model
    real_evaluate = train.evaluate_model
    calls = {"fit": 0, "cv": 0, "test": 0}

    def checked_fit(X, y, model=None):
        pd.testing.assert_frame_equal(X, X_train)
        pd.testing.assert_series_equal(y, y_train)
        calls["fit"] += 1
        return real_fit(X, y, model)

    def checked_cv(model, X, y, **kwargs):
        pd.testing.assert_frame_equal(X, X_train)
        pd.testing.assert_series_equal(y, y_train)
        assert kwargs["cv"] is train.CROSS_VALIDATION
        assert kwargs["scoring"] == "roc_auc" and kwargs["n_jobs"] == 1
        scores = cross_validate(model, X, y, return_estimator=True, **kwargs)
        for (fit_rows, validation_rows), fitted in zip(kwargs["cv"].split(X, y), scores["estimator"]):
            assert set(X.index[fit_rows]).isdisjoint(X_test.index)
            assert set(X.index[validation_rows]).isdisjoint(X_test.index)
            if isinstance(fitted, Pipeline):
                scaler = fitted.named_steps["scaler"]
                assert scaler.n_samples_seen_ == len(fit_rows) == 2560
                np.testing.assert_allclose(scaler.mean_, X.iloc[fit_rows].mean())
        calls["cv"] += 1
        return scores["test_score"]

    def checked_evaluate(model, X, y):
        pd.testing.assert_frame_equal(X, X_test)
        pd.testing.assert_series_equal(y, y_test)
        calls["test"] += 1
        return real_evaluate(model, X, y)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train, "train_model", checked_fit)
        patch.setattr(train, "cross_val_score", checked_cv)
        patch.setattr(train, "evaluate_model", checked_evaluate)
        models, comparison = train.compare_models(*split)
    return models, comparison, split, calls


def test_models_share_split_and_cv_fits_training_rows_only(ensemble_results):
    models, comparison, _, calls = ensemble_results
    assert calls == {"fit": 3, "cv": 3, "test": 3}
    assert list(models) == ["Logistic Regression", "Random Forest", "XGBoost"]
    assert train.CROSS_VALIDATION.n_splits == 5
    assert train.CROSS_VALIDATION.shuffle and train.CROSS_VALIDATION.random_state == 42
    assert models["Random Forest"].oob_score
    assert 0 <= models["Random Forest"].oob_score_ <= 1
    assert comparison["CV ROC AUC mean"].between(0, 1).all()
    assert comparison["CV ROC AUC std"].ge(0).all()
    np.testing.assert_allclose(comparison["Train-CV gap"],
                               comparison["Training ROC AUC"] - comparison["CV ROC AUC mean"])


def test_all_ensemble_probabilities_metrics_and_confusion_counts(ensemble_results):
    models, comparison, (_, X_test, _, y_test), _ = ensemble_results
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)
        assert probabilities.shape == (800, 2)
        assert np.isfinite(probabilities).all()
        assert ((0 <= probabilities) & (probabilities <= 1)).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-7)
        metrics, matrix = train.evaluate_model(model, X_test, y_test)
        assert matrix.to_numpy().sum() == len(y_test)
        for metric in ["Precision", "Recall", "F1", "ROC AUC"]:
            assert 0 <= metrics[metric] <= 1
            assert comparison.loc[name, f"Test {metric}"] == pytest.approx(metrics[metric])


def test_comparison_report_preserves_notes_and_prior_results(ensemble_results, tmp_path):
    models, comparison, _, _ = ensemble_results
    report_path = tmp_path / "modelling_report.md"
    previous = "# Modelling report\n\n## Baseline and Logistic Regression\n\nKeep results.\n\n## Notes\n\nKeep notes.\n"
    report_path.write_text(previous, encoding="utf-8")
    train.write_comparison_report(models, comparison, report_path)
    first = report_path.read_text(encoding="utf-8")
    train.write_comparison_report(models, comparison, report_path)
    assert first.startswith(previous)
    assert report_path.read_text(encoding="utf-8") == first
    assert first.count("## Ensemble Model Comparison\n") == 1
    assert first.count("## Cross-Validation and Overfitting\n") == 1
