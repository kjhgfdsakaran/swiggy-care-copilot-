import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.train import (evaluate_thresholds, prepare_dataset, save_risk_threshold,
                       split_dataset, write_threshold_report)


ROOT = Path(__file__).resolve().parents[1]


def test_threshold_boundaries_confusion_counts_and_exact_costs():
    results, threshold = evaluate_thresholds([1, 0, 1, 0], [0.2, 0.3, 0.4, 0.5])
    assert results.index.tolist() == [0.2, 0.3, 0.4, 0.5]
    np.testing.assert_array_equal(results[["TP", "TN", "FP", "FN"]],
                                  [[2, 0, 2, 0], [1, 0, 2, 1], [1, 1, 1, 1], [0, 1, 1, 2]])
    assert results["Total cost (INR)"].tolist() == [30, 150, 135, 255]
    assert threshold == 0.2
    assert results.loc[0.2, "Precision"] == 0.5
    assert results.loc[0.2, "Recall"] == 1
    assert results.loc[0.2, "F1"] == pytest.approx(2 / 3)


def test_equal_costs_select_the_higher_threshold():
    results, threshold = evaluate_thresholds([0, 1], [0.1, 0.9])
    assert results["Total cost (INR)"].eq(0).all()
    assert threshold == 0.5


@pytest.mark.parametrize("probabilities", [[np.nan, 0.5], [np.inf, 0.5], [-0.1, 0.5], [1.1, 0.5], [0.5]])
def test_thresholds_reject_invalid_probabilities(probabilities):
    with pytest.raises(ValueError, match="probabilities"):
        evaluate_thresholds([0, 1], probabilities)


def test_recorded_threshold_matches_the_saved_champions_cheapest_cost():
    from src.predict import RISK_THRESHOLD

    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    features, target, _ = prepare_dataset(orders, categories)
    _, X_test, _, y_test = split_dataset(features, target)
    champion = joblib.load(ROOT / "models/model_v2.pkl")
    probabilities = champion.predict_proba(X_test)[:, 1]
    results, threshold = evaluate_thresholds(y_test, probabilities)
    assert RISK_THRESHOLD == threshold
    assert results.loc[threshold, "Total cost (INR)"] == results["Total cost (INR)"].min()
    assert results[["TP", "TN", "FP", "FN"]].sum(axis=1).eq(len(y_test)).all()
    for cutoff, row in results.iterrows():
        predicted = probabilities >= cutoff
        fp = ((y_test == 0) & predicted).sum()
        fn = ((y_test == 1) & ~predicted).sum()
        assert row["Total cost (INR)"] == 15 * fp + 120 * fn
        assert row[["Precision", "Recall", "F1"]].between(0, 1).all()


def test_threshold_recording_and_report_updates_preserve_other_content(tmp_path):
    predict_path = tmp_path / "predict.py"
    source = '"""Prediction placeholder."""\n\n# Keep this note.\n'
    predict_path.write_text(source, encoding="utf-8")
    save_risk_threshold(0.3, predict_path)
    save_risk_threshold(0.2, predict_path)
    first_source = predict_path.read_text(encoding="utf-8")
    save_risk_threshold(0.2, predict_path)
    assert first_source.startswith(source)
    assert first_source.count("RISK_THRESHOLD = ") == 1
    assert "RISK_THRESHOLD = 0.2" in first_source
    assert predict_path.read_text(encoding="utf-8") == first_source

    results, threshold = evaluate_thresholds([1, 0, 1, 0], [0.2, 0.3, 0.4, 0.5])
    report_path = tmp_path / "modelling_report.md"
    previous = "# Modelling report\n\n## Champion Model Selection\n\nKeep selection.\n\n## Notes\n\nKeep notes.\n"
    report_path.write_text(previous, encoding="utf-8")
    write_threshold_report(results, threshold, "Example", report_path)
    first_report = report_path.read_text(encoding="utf-8")
    write_threshold_report(results, threshold, "Example", report_path)
    assert first_report.startswith(previous)
    assert report_path.read_text(encoding="utf-8") == first_report
    assert first_report.count("## Cost-Based Decision Threshold\n") == 1
