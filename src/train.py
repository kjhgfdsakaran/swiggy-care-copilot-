"""Prepare the shared split and evaluate logistic regression. Run python -m src.train."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import read_orders, update_report


MODEL_FEATURES = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km",
    "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
    "customer_tenure_days", "orders_last_90d", "avg_order_value_inr", "is_high_value_order",
    "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
    "value_per_item", "membership_level_code",
    "city_tier_Metro", "city_tier_Tier-2",
    "cuisine_category_North Indian", "cuisine_category_South Indian", "cuisine_category_Biryani",
    "cuisine_category_Fast Food", "cuisine_category_Desserts", "cuisine_category_Chinese",
    "payment_mode_UPI", "payment_mode_Card", "payment_mode_Cash on Delivery", "payment_mode_Wallet",
    "weather_Clear", "weather_Rain",
]


def prepare_dataset(orders, segment_categories):
    """Return numeric predictors, target and row-aligned identifiers/city metadata."""
    if not orders.index.is_unique or not orders["order_id"].is_unique:
        raise ValueError("Order IDs and row indices must be unique before splitting.")
    if not orders["refund_requested"].isin([0, 1]).all():
        raise ValueError("refund_requested must contain only 0 and 1.")
    if not orders["segment"].isin(segment_categories).all():
        raise ValueError("Every segment must match a category saved by the segmenter.")
    features = orders[MODEL_FEATURES].copy()
    segments = pd.Series(pd.Categorical(orders["segment"], categories=segment_categories),
                         index=orders.index, name="segment")
    features = pd.concat([features, pd.get_dummies(segments, prefix="segment", dtype=int)], axis=1)
    if not np.isfinite(features).all().all():
        raise ValueError("Model features must be numeric, finite and nonmissing.")
    target = orders["refund_requested"].copy()
    metadata = orders[["order_id", "customer_id", "city_tier"]].copy()
    return features, target, metadata


def split_dataset(features, target):
    """Keep one deterministic, stratified order-level split for every model."""
    return train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)


def train_model(X_train, y_train, model=None):
    """Fit only training rows; optionally accept a later task's classifier."""
    if model is None:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, max_iter=2000)),
        ])
    return model.fit(X_train, y_train)


def evaluate_model(model, X_test, y_test):
    """Evaluate any fitted binary classifier that provides predict_proba()."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, probabilities),
    }
    matrix = pd.DataFrame(confusion_matrix(y_test, predictions, labels=[0, 1]),
                          index=["Actual no refund", "Actual refund"],
                          columns=["Predicted no refund", "Predicted refund"])
    return metrics, matrix


def write_split_report(X_train, X_test, y_train, y_test, report_path):
    distribution = pd.DataFrame([
        {"Set": name, "Orders": len(target), "No refund (0)": int((target == 0).sum()),
         "Refund (1)": int((target == 1).sum()), "Refund percentage": target.mean() * 100}
        for name, target in [("Training", y_train), ("Testing", y_test)]
    ]).set_index("Set")
    feature_names = ", ".join(f"`{column}`" for column in X_train.columns)
    report = f"""# Modelling report

## Train-Test Split

Part B, Task 2. The target is `refund_requested`, where 1 means a refund was requested. Predictions are intended **after delivery but before a refund complaint**: `actual_delivery_min`, `delay_min`, and `delay_ratio` require completed-delivery information.

### Shared Split and Class Distribution

`train_test_split(test_size=0.2, random_state=42, stratify=y)` produces {len(X_train)} training orders and {len(X_test)} test orders. All subsequent models reuse `prepare_dataset()` and `split_dataset()`; no model selects a different split.

{distribution.to_markdown(floatfmt=".6f")}

The split is by order, so a customer may occur in both sets; this is not an evaluation on entirely unseen customers. Original row indices are retained. `prepare_dataset()` returns separate metadata containing `order_id`, `customer_id`, and the original `city_tier`, aligned by those indices for later fairness evaluation.

### Explicit Model Inputs

The model matrix has {X_train.shape[1]} columns. `segment` is one-hot encoded using the complete, ordered categories saved in `segmenter.pkl`, so subsets retain the same columns. The remaining columns are explicitly listed in `MODEL_FEATURES`:

{feature_names}

Identifiers, `refund_requested`, `order_date`, `city`, raw categorical strings, and `distance_band` are excluded. Encoded membership and nominal categories are used instead of their raw strings; numeric distance already represents `distance_band`. The target and metadata remain separate from model inputs.

No modelling scaler is fitted during dataset preparation or splitting. The classifier's preprocessing must be fitted on training rows only; whole-dataset cleaning and customer segmentation remain the documented assignment simplifications.

Reproduce with `python -m src.train` after `python -m src.segments`.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: train {X_train.shape}, test {X_test.shape}, stratified on refunds.")


def write_evaluation_report(baseline_accuracy, model, metrics, matrix, report_path):
    baseline = pd.DataFrame({"Test accuracy": [baseline_accuracy]}, index=["Always no refund"])
    results = pd.Series(metrics, name="Test value").to_frame()
    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]
    report = f"""# Modelling report

## Baseline and Logistic Regression

Part B, Task 3. Both evaluations use the unchanged test set from Task 2.

### Always-No-Refund Baseline

{baseline.to_markdown(floatfmt=".6f")}

Most orders do not request refunds, so predicting class 0 for every order achieves high accuracy by following the majority class. It misses every actual refund request, which is why accuracy alone hides poor minority-class performance.

### Logistic Regression Setup

The model is a scikit-learn `Pipeline` containing `StandardScaler` and `LogisticRegression(random_state=42, max_iter={classifier.max_iter})`, using the default L2 regularization (`C={classifier.C}`) and `{classifier.solver}` solver. The entire pipeline is fitted on only {int(scaler.n_samples_seen_)} training rows, so its scaling means and variances never use the test rows. Optimization completed in {int(classifier.n_iter_.max())} iterations.

Predictions use the default 0.5 decision threshold. Precision, recall and F1 treat refund class 1 as positive; ROC AUC is calculated from `predict_proba()` probabilities for class 1, not from hard class predictions.

### Logistic Regression Test Metrics

{results.to_markdown(floatfmt=".6f")}

### Logistic Regression Confusion Matrix

Rows are actual classes; columns are predicted classes.

{matrix.to_markdown()}

No hyperparameter tuning, threshold optimization, or model selection based on test results has been performed. `train_model()` accepts another classifier and `evaluate_model()` works with binary classifiers offering `predict_proba()`, allowing later Random Forest and XGBoost tasks to reuse the same preparation, split and evaluation code. Tasks B4-B9 remain pending.

Reproduce with `python -m src.train`. The train-only modelling scaler is distinct from the whole-dataset segmentation scaler required by Task 1.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: baseline accuracy {baseline_accuracy:.6f}, "
          f"logistic F1 {metrics['F1']:.6f}, ROC AUC {metrics['ROC AUC']:.6f}.")


def main():
    root = Path(__file__).resolve().parents[1]
    orders = read_orders(root / "data/processed/orders_model.csv")
    with (root / "models/segmenter.pkl").open("rb") as file:
        segmenter = pickle.load(file)
    features, target, metadata = prepare_dataset(orders, segmenter["segment_categories"])
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    write_split_report(X_train, X_test, y_train, y_test, root / "docs/modelling_report.md")
    baseline_predictions = np.zeros(len(y_test), dtype=int)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    model = train_model(X_train, y_train)
    metrics, matrix = evaluate_model(model, X_test, y_test)
    write_evaluation_report(baseline_accuracy, model, metrics, matrix, root / "docs/modelling_report.md")


if __name__ == "__main__":
    main()
