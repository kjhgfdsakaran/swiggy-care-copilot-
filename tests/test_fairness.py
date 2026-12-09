import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.predict import RISK_THRESHOLD
from src.train import evaluate_fairness, prepare_dataset, split_dataset, write_fairness_report


ROOT = Path(__file__).resolve().parents[1]


def test_fairness_rates_match_saved_champion_predictions(tmp_path):
    orders = pd.read_csv(ROOT / "data/processed/orders_model.csv")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    X, y, metadata = prepare_dataset(orders, categories)
    _, X_test, _, y_test = split_dataset(X, y)
    city = metadata.loc[X_test.index, "city_tier"]
    probabilities = joblib.load(ROOT / "models/model_v2.pkl").predict_proba(X_test)[:, 1]
    summary, gaps = evaluate_fairness(y_test, probabilities, city, RISK_THRESHOLD)
    assert summary["Test orders"].sum() == 800
    assert summary["Actual refunds"].sum() == 85
    for group in ["Metro", "Tier-2"]:
        mask = city == group
        actual, risky = y_test[mask].to_numpy(), probabilities[mask] >= RISK_THRESHOLD
        tp = ((actual == 1) & risky).sum()
        fp = ((actual == 0) & risky).sum()
        assert summary.loc[group, "Predicted risky"] == risky.sum()
        assert summary.loc[group, "Predicted risky (%)"] == pytest.approx(100 * risky.mean())
        assert summary.loc[group, "Recall (%)"] == pytest.approx(100 * tp / actual.sum())
        assert summary.loc[group, "Precision (%)"] == pytest.approx(100 * tp / risky.sum())
        assert summary.loc[group, "False-positive rate (%)"] == pytest.approx(100 * fp / (actual == 0).sum())
    np.testing.assert_allclose(gaps.iloc[:, 0], (summary.iloc[0, 3:] - summary.iloc[1, 3:]).abs())
    with pytest.raises(ValueError, match="indices"):
        evaluate_fairness(y_test, probabilities, city.iloc[::-1], RISK_THRESHOLD)
    path = tmp_path / "report.md"
    note = "# Modelling report\n\n## Notes\n\nKeep this.\n"
    path.write_text(note, encoding="utf-8")
    write_fairness_report(summary, gaps, RISK_THRESHOLD, path)
    first = path.read_text(encoding="utf-8")
    write_fairness_report(summary, gaps, RISK_THRESHOLD, path)
    assert path.read_text(encoding="utf-8") == first
    assert first.startswith(note)


def test_undefined_group_rates_are_not_reported_as_zero():
    actual = pd.Series([0, 0, 1, 1])
    city = pd.Series(["Metro", "Metro", "Tier-2", "Tier-2"])
    summary, _ = evaluate_fairness(actual, [0.1, 0.1, 0.5, 0.5], city, 0.2)
    assert pd.isna(summary.loc["Metro", "Recall (%)"])
    assert pd.isna(summary.loc["Metro", "Precision (%)"])
    assert pd.isna(summary.loc["Tier-2", "False-positive rate (%)"])
