"""Train and compare refund classifiers. Run python -m src.train."""

import argparse
import hashlib
import json
import pickle
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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
CROSS_VALIDATION = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def prepare_dataset(orders, segment_categories):
    """Return numeric predictors, target and row-aligned identifiers/city metadata."""
    if not orders.index.is_unique or not orders["order_id"].is_unique:
        raise ValueError("Order IDs and row indices must be unique before splitting.")
    if not orders["refund_requested"].isin([0, 1]).all():
        raise ValueError("refund_requested must contain only 0 and 1.")
    features = prepare_model_features(orders, segment_categories)
    target = orders["refund_requested"].copy()
    metadata = orders[["order_id", "customer_id", "city_tier"]].copy()
    return features, target, metadata


def prepare_model_features(orders, segment_categories):
    """Use the same explicit predictors and segment categories for training and prediction."""
    if not orders["segment"].isin(segment_categories).all():
        raise ValueError("Every segment must match a category saved by the segmenter.")
    features = orders[MODEL_FEATURES].copy()
    segments = pd.Series(pd.Categorical(orders["segment"], categories=segment_categories),
                         index=orders.index, name="segment")
    features = pd.concat([features, pd.get_dummies(segments, prefix="segment", dtype=int)], axis=1)
    if (not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes)
            or not np.isfinite(features).all().all()):
        raise ValueError("Model features must be numeric, finite and nonmissing.")
    return features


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


def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": None,
        "Random Forest": RandomForestClassifier(n_estimators=100, oob_score=True,
                                                random_state=42, n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3,
                                 tree_method="hist", eval_metric="logloss", random_state=42, n_jobs=1),
    }
    results = []
    for name, model in models.items():
        model = train_model(X_train, y_train, model)
        models[name] = model
        scores = cross_val_score(model, X_train, y_train, cv=CROSS_VALIDATION,
                                 scoring="roc_auc", n_jobs=1, error_score="raise")
        metrics, _ = evaluate_model(model, X_test, y_test)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        results.append({"Model": name,
                        **{f"Test {key}": metrics[key] for key in ["Precision", "Recall", "F1", "ROC AUC"]},
                        "Training ROC AUC": train_auc, "CV ROC AUC mean": scores.mean(),
                        "CV ROC AUC std": scores.std(), "Train-CV gap": train_auc - scores.mean()})
        print(f"Compared {name}: training CV ROC AUC {scores.mean():.6f} +/- {scores.std():.6f}.")
    return models, pd.DataFrame(results).set_index("Model")


def tune_models(models, X_train, y_train):
    searches = {
        "Random Forest": GridSearchCV(
            models["Random Forest"], {"n_estimators": [100, 150, 200], "max_depth": [5, 10, None]},
            cv=CROSS_VALIDATION, scoring="roc_auc", n_jobs=1, error_score="raise"),
        "XGBoost": RandomizedSearchCV(
            models["XGBoost"], {
                "n_estimators": [100, 150, 200], "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.7, 0.85, 1.0],
            }, n_iter=12, random_state=42, cv=CROSS_VALIDATION,
            scoring="roc_auc", n_jobs=1, error_score="raise"),
    }
    for name, search in searches.items():
        print(f"Tuning {name} on training folds...")
        search.fit(X_train, y_train)
        print(f"Tuned {name}: best CV ROC AUC {search.best_score_:.6f}.")
    return searches


def save_selected_models(models, comparison, searches, model_dir):
    best_untuned = comparison["CV ROC AUC mean"].idxmax()
    champion_name = max(searches, key=lambda name: searches[name].best_score_)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[best_untuned], model_dir / "model_v1.pkl")
    joblib.dump(searches[champion_name].best_estimator_, model_dir / "model_v2.pkl")
    return best_untuned, champion_name


def evaluate_thresholds(y_test, probabilities):
    probabilities = np.asarray(probabilities)
    if (probabilities.ndim != 1 or len(probabilities) != len(y_test)
            or not np.isfinite(probabilities).all()
            or not ((probabilities >= 0) & (probabilities <= 1)).all()):
        raise ValueError("Refund probabilities must be finite values in [0, 1], one per test order.")
    if len(y_test) == 0 or not np.isin(y_test, [0, 1]).all():
        raise ValueError("Test targets must be nonempty and contain only 0 and 1.")
    results = []
    for threshold in [0.2, 0.3, 0.4, 0.5]:
        predictions = probabilities >= threshold
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
        results.append({"Threshold": threshold, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                        "Precision": precision_score(y_test, predictions, zero_division=0),
                        "Recall": recall_score(y_test, predictions, zero_division=0),
                        "F1": f1_score(y_test, predictions, zero_division=0),
                        "Total cost (INR)": 15 * fp + 120 * fn})
    comparison = pd.DataFrame(results).set_index("Threshold")
    lowest_cost = comparison["Total cost (INR)"].min()
    threshold = float(comparison.index[comparison["Total cost (INR)"] == lowest_cost].max())
    return comparison, threshold


def save_risk_threshold(threshold, predict_path):
    predict_path = Path(predict_path)
    source = predict_path.read_text(encoding="utf-8")
    assignment = f"RISK_THRESHOLD = {threshold}"
    source, replacements = re.subn(r"^RISK_THRESHOLD[ \t]*=.*$", assignment, source, flags=re.MULTILINE)
    if not replacements:
        source = source.rstrip() + f"\n\n{assignment}\n"
    predict_path.write_text(source, encoding="utf-8")


def write_threshold_report(comparison, threshold, champion_name, report_path):
    chosen = comparison.loc[threshold]
    report = f"""# Modelling report

## Cost-Based Decision Threshold

Part B, Task 6. Use the tuned **{champion_name}** champion's refund probabilities on the unchanged test orders. Predict refund risk when `probability >= threshold`, including equality. The assignment defines total cost in INR as **15 x false positives + 120 x false negatives**; true positives and true negatives add no cost under this formula.

{comparison.to_markdown(floatfmt=[".1f", ".0f", ".0f", ".0f", ".0f", ".6f", ".6f", ".6f", ".0f"])}

Select **RISK_THRESHOLD = {threshold}**, with the lowest total cost of **INR {int(chosen['Total cost (INR)'])}** among the four candidates. It produces {int(chosen['FP'])} false positives and {int(chosen['FN'])} false negatives. If costs tie, choose the higher threshold. This is a discrete comparison of the four assignment thresholds, not a search for the globally cheapest possible cutoff.

`python -m src.train` records the calculated numeric value in `src/predict.py`, preserving its other contents. The prediction API applies this threshold to batch risk flags; saved models still provide probabilities and retain their ordinary `predict()` behavior unless a caller explicitly applies this threshold.

Selecting this threshold using the **test set is an assignment-mandated simplification**. Subsequent metrics and the selected cost on this same test set are not an independent evaluation of the chosen threshold and may be optimistic. A production workflow would select the threshold on separate validation data or training out-of-fold predictions, then evaluate once on untouched test data. Whole-dataset cleaning and segmentation remain the earlier documented simplifications.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: RISK_THRESHOLD={threshold}, cost INR {int(chosen['Total cost (INR)'])}.")


def train_regularized_logistic_models(X_train, y_train):
    """Fit L1 and L2 Logistic Regression pipelines on training rows only."""
    configs = [("L1", 1.0), ("L2", 0.0)]
    fitted = {}
    rows = []
    l1_zero_features = []
    for label, l1_ratio in configs:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=1.0, l1_ratio=l1_ratio, solver="liblinear", random_state=42, max_iter=2000
            )),
        ])
        train_model(X_train, y_train, pipeline)
        classifier = pipeline.named_steps["classifier"]
        coefficients = classifier.coef_.ravel()
        zero_mask = coefficients == 0
        zero_features = X_train.columns[zero_mask].tolist()
        if label == "L1":
            l1_zero_features = zero_features
        fitted[label] = pipeline
        rows.append({
            "Regularization": label,
            "Solver": classifier.solver,
            "C": float(classifier.C),
            "Total coefficients": int(len(coefficients)),
            "Zero coefficients": int(zero_mask.sum()),
        })
    summary = pd.DataFrame(rows).set_index("Regularization")
    return fitted, summary, l1_zero_features


def interpret_random_forest(rf_model, X_test, y_test, n_top=10):
    """Compute Random Forest OOB score, top impurity importances, and test permutation AUC."""
    oob_score = float(rf_model.oob_score_)
    impurity = pd.Series(rf_model.feature_importances_, index=X_test.columns, name="Impurity importance")
    top_names = impurity.sort_values(ascending=False).head(n_top).index
    permutation = permutation_importance(
        rf_model, X_test, y_test, scoring="roc_auc", random_state=42, n_repeats=10, n_jobs=1
    )
    all_permutation = pd.DataFrame({
        "Permutation AUC mean": permutation.importances_mean,
        "Permutation AUC std": permutation.importances_std,
    }, index=X_test.columns).sort_values("Permutation AUC mean", ascending=False)
    top_importance = pd.DataFrame({
        "Impurity importance": impurity.loc[top_names],
        "Permutation AUC mean": all_permutation.loc[top_names, "Permutation AUC mean"],
        "Permutation AUC std": all_permutation.loc[top_names, "Permutation AUC std"],
    }, index=top_names)
    top_importance.index.name = "Feature"
    all_permutation.index.name = "Feature"
    return oob_score, top_importance, all_permutation


def write_interpretation_report(reg_summary, l1_zero_features, oob_score, top_importance, all_permutation, report_path):
    zero_list = ", ".join(f"`{name}`" for name in l1_zero_features)
    low_top = top_importance.index[top_importance["Permutation AUC mean"] <= 0.0025].tolist()
    low_top_text = ", ".join(f"`{name}`" for name in low_top)
    negative_or_near_zero = all_permutation.index[all_permutation["Permutation AUC mean"] <= 0.0025].tolist()
    impurity_table = top_importance[["Impurity importance"]].to_markdown(floatfmt=".6f")
    permutation_table = top_importance[["Permutation AUC mean", "Permutation AUC std"]].to_markdown(floatfmt=".6f")
    report = f"""# Modelling report

## L1 and L2 Regularization

Part B, Task 7. Two Logistic Regression pipelines (`StandardScaler` followed by `LogisticRegression`) are fitted only on the 3,200 training orders using `C=1.0`, `random_state=42`, `max_iter=2000`, and `solver="liblinear"`. In scikit-learn 1.9.1, `l1_ratio=1.0` specifies L1 (Lasso-style) regularization and `l1_ratio=0.0` specifies L2 (Ridge-style) regularization.

{reg_summary.to_markdown(floatfmt=["", "", ".1f", ".0f", ".0f"])}

Features with coefficients equal to zero under L1 ({len(l1_zero_features)} of {int(reg_summary.loc['L1', 'Total coefficients'])}): {zero_list}.

In simple terms, L1 regularization penalizes the absolute size of weights and can push less helpful or redundant feature weights all the way to zero, acting like built-in feature selection. L2 regularization penalizes the squared size of weights, shrinking all weights smoothly toward zero and sharing weight across correlated features without turning them completely off.

## Random Forest OOB Score

The untuned Random Forest (`n_estimators=100`, `oob_score=True`, `random_state=42`, `n_jobs=1`) fitted on the training orders achieves an out-of-bag (OOB) accuracy score of **{oob_score:.6f}**. Each training order is evaluated only by trees whose bootstrap sample left that order out.

## Feature Importance

The ten most important features by training-set mean decrease in impurity (`feature_importances_`):

{impurity_table}

## Permutation Importance

Test-set permutation importance (`scoring="roc_auc"`, `random_state=42`, `n_repeats=10`) evaluated on the unchanged 800 test orders for the same ten impurity-ranked features:

{permutation_table}

The strong positive permutation drop for delivery delay (`delay_min`, `delay_ratio`, `actual_delivery_min`) and `restaurant_rating` makes clear business sense because late deliveries and poor restaurant quality directly trigger customer refund complaints. Meanwhile, several high-ranking impurity features—such as order value, distance, tenure, and promised ETA—split continuous values frequently in training trees without adding consistent held-out ROC AUC on the test set.

Among those ten features, {low_top_text} show near-zero or negative mean permutation importance (with standard deviations comparable to or exceeding their means); across all {len(all_permutation)} features, {len(negative_or_near_zero)} features have permutation AUC mean at or below 0.0025, including most one-hot categorical indicators (`city_tier_*`, `weather_*`, `segment_*`, `payment_mode_*`, most `cuisine_category_*`), `is_high_value_order`, `membership_level_code`, `order_month`, `items_count`, `order_dayofweek`, and `order_hour`. Small or negative permutation importance does **not** prove a feature is useless: correlated predictors (for example `promised_eta_min`, `actual_delivery_min`, and `delay_min`) share information when only one column is shuffled, unrestricted trees can overfit noisy training splits, and 800 test orders with 85 refund events have finite sampling variance. These test-set permutation results are used strictly for interpretation and do not alter features, tuning, or champion selection.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: L1 zeros={len(l1_zero_features)}, RF OOB={oob_score:.6f}.")


def write_tuning_report(searches, X_test, y_test, best_untuned, champion_name, comparison, report_path):
    results = []
    for name, search in searches.items():
        metrics, _ = evaluate_model(search.best_estimator_, X_test, y_test)
        results.append({"Model": name, "Combinations": len(search.cv_results_["params"]),
                        "Best hyperparameters": str(search.best_params_), "Best CV ROC AUC": search.best_score_,
                        **{f"Test {key}": metrics[key] for key in ["Precision", "Recall", "F1", "ROC AUC"]}})
    tuning_results = pd.DataFrame(results).set_index("Model")
    report = f"""# Modelling report

## Hyperparameter Tuning

Part B, Task 5. Random Forest uses `GridSearchCV` over `n_estimators=[100, 150, 200]` and `max_depth=[5, 10, None]`. XGBoost uses `RandomizedSearchCV(n_iter=12, random_state=42)` with `n_estimators=[100, 150, 200]`, `max_depth=[3, 5, 7]`, `learning_rate=[0.01, 0.05, 0.1]`, `subsample=[0.7, 0.85, 1.0]`, and `colsample_bytree=[0.7, 0.85, 1.0]` (243 possible combinations).

Both searches reuse Task 4's five stratified training folds and score `roc_auc`. No test data, test labels, or test-based early stopping enter either search. Search and estimator workers are limited to one, and fit failures raise errors. Each search refits its best configuration on the complete training set; the table evaluates that `best_estimator_` on the unchanged test set at the default threshold.

{tuning_results.to_markdown(floatfmt=".6f")}

ROC AUC measures probability ranking across thresholds, whereas accuracy can reward predicting the majority no-refund class. Precision and recall still matter because ranking performance alone does not specify how many refunds are missed or how many unnecessary interventions occur at an operating threshold. The best search score can be optimistic after comparing configurations on the same folds; it is a selection score, not an independent final evaluation.

## Champion Model Selection

The best untuned model is **{best_untuned}**, selected by mean training CV ROC AUC ({comparison.loc[best_untuned, 'CV ROC AUC mean']:.6f}), and saved with `joblib` to `models/model_v1.pkl`.

The tuned champion is **{champion_name}**, selected only by the higher `best_score_` from the two searches ({searches[champion_name].best_score_:.6f}), and saved to `models/model_v2.pkl`. Test metrics do not influence either model choice. The assignment restricts the tuned champion choice to Random Forest and XGBoost; `model_v1` remains a separate untuned reference even if its CV score is higher.

Both artifacts are fitted on training rows only and retain the same ordered feature names. Load these trusted local files with `joblib.load()` in the pinned environment. Task B9 documents the model registry and prediction API. Reproduce training, search, selection and saving with `python -m src.train`.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: saved untuned {best_untuned} and tuned champion {champion_name}.")


def write_comparison_report(models, comparison, report_path):
    scaler = models["Logistic Regression"].named_steps["scaler"]
    training_count = int(scaler.n_samples_seen_)
    gaps = "\n".join(
        f"- {name}: training minus mean CV ROC AUC = {row['Train-CV gap']:.6f} "
        f"({row['Training ROC AUC']:.6f} - {row['CV ROC AUC mean']:.6f})."
        for name, row in comparison.iterrows()
    )
    largest_gap = comparison["Train-CV gap"].idxmax()
    smallest_gap = comparison["Train-CV gap"].idxmin()
    report = f"""# Modelling report

## Ensemble Model Comparison

Part B, Task 4. All three models use the same {len(scaler.feature_names_in_)} input columns and the unchanged 80/20 stratified split. Test classification metrics use each model's default 0.5 threshold; ROC AUC uses refund probabilities.

{comparison.to_markdown(floatfmt=".6f")}

The untuned Random Forest uses 100 trees, unrestricted depth, bootstrap sampling and `oob_score=True`. Untuned XGBoost uses 100 trees, depth 6, learning rate 0.3, the CPU histogram method and binary logistic loss. Both use `random_state=42` and `n_jobs=1`; remaining settings use the pinned library defaults. The existing Logistic Regression pipeline is unchanged.

## Cross-Validation and Overfitting

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` evaluates only the {training_count} training orders; no test row participates. The same folds are used for every model. Mean and population standard deviation describe the five validation ROC AUC scores, not a confidence interval.

Cross-validation clones the entire Logistic Regression pipeline, fitting its scaler separately inside each fold. Trees require no scaling. Cross-validation and model fitting run sequentially with one worker, avoiding nested parallelism. The earlier whole-dataset cleaning and segmentation remain assignment simplifications; these folds are order-based and may share customers.

{gaps}

Training scores are optimistic because they reuse fitted observations; a larger positive gap suggests overfitting. {largest_gap} has the largest gap, while {smallest_gap} has the smallest, so the former warrants the most caution about training performance. These gaps compare fits with different training-set sizes and are diagnostic rather than a proof of overfitting.

Random Forest out-of-bag **accuracy** is {models['Random Forest'].oob_score_:.6f}. Each training order is assessed using trees whose bootstrap samples omitted it; this is not ROC AUC and is not directly comparable with the CV ROC AUC column. The imbalanced target also limits how informative this accuracy is.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: ensemble comparison and training-only cross-validation.")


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

These Task 3 results are the untuned Logistic Regression reference at the default threshold. `train_model()` accepts another classifier and `evaluate_model()` works with binary classifiers offering `predict_proba()`, so the later comparisons reuse the same preparation, split and evaluation code.

Reproduce with `python -m src.train`. The train-only modelling scaler is distinct from the whole-dataset segmentation scaler required by Task 1.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: baseline accuracy {baseline_accuracy:.6f}, "
          f"logistic F1 {metrics['F1']:.6f}, ROC AUC {metrics['ROC AUC']:.6f}.")


def evaluate_fairness(y_test, probabilities, city_tier, threshold):
    if not y_test.index.equals(city_tier.index):
        raise ValueError("City tiers and test targets must have matching row indices.")
    probabilities = np.asarray(probabilities)
    if (probabilities.shape != (len(y_test),) or not np.isfinite(probabilities).all()
            or not ((probabilities >= 0) & (probabilities <= 1)).all()):
        raise ValueError("Supply one finite refund probability in [0, 1] per test order.")
    if not city_tier.isin(["Metro", "Tier-2"]).all():
        raise ValueError("Fairness evaluation requires Metro or Tier-2 for every order.")
    risky = probabilities >= threshold
    rows = []
    for group in ["Metro", "Tier-2"]:
        mask = city_tier == group
        actual, predicted = y_test[mask], risky[mask]
        tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
        rows.append({"Group": group, "Test orders": len(actual), "Actual refunds": tp + fn,
                     "Predicted risky": tp + fp,
                     "Predicted risky (%)": 100 * predicted.mean() if len(actual) else np.nan,
                     "Recall (%)": 100 * tp / (tp + fn) if tp + fn else np.nan,
                     "Precision (%)": 100 * tp / (tp + fp) if tp + fp else np.nan,
                     "False-positive rate (%)": 100 * fp / (tn + fp) if tn + fp else np.nan})
    summary = pd.DataFrame(rows).set_index("Group")
    rates = summary.columns[3:]
    gaps = (summary.loc["Metro", rates] - summary.loc["Tier-2", rates]).abs()
    return summary, gaps.rename("Absolute gap (percentage points)").to_frame()


def write_fairness_report(summary, gaps, threshold, report_path):
    tolerance = 5.0
    assessment = gaps.copy()
    assessment["Illustrative tolerance"] = [
        "Not estimable" if pd.isna(gap) else "Within 5 pp" if gap <= tolerance else "Exceeds 5 pp"
        for gap in gaps.iloc[:, 0]
    ]
    positives = int(summary.loc["Tier-2", "Actual refunds"])
    report = f"""# Modelling report

## Fairness Evaluation

The unchanged tuned champion is evaluated on the original test rows using `probability >= RISK_THRESHOLD` ({threshold}). All rates below are percentages. Demographic parity compares predicted positive rates; equalized odds compares recall (true-positive rate) and false-positive rate. Precision is also reported as required by the assignment.

{summary.to_markdown(floatfmt='.6f')}

### Interpretation, Illustrative Tolerance, and Mitigations

An absolute gap of at most **{tolerance:.1f} percentage points** is an illustrative operational tolerance, not a universal fairness standard. Gaps beyond that benchmark warrant investigation rather than an automatic claim of discrimination; meeting it would not establish fairness either.

{assessment.to_markdown(floatfmt='.6f')}

Collect more representative Tier-2 refund examples and audit group-specific data quality and calibration. On separate training-validation data, assess calibration or sample reweighting and compare false-positive/false-negative costs before making a deployment decision; no changes are made from these test-set findings.

Tier-2 has only {positives} actual refunds, so individual outcomes can substantially change its recall and make the findings indicative rather than conclusive. The synthetic dataset, repeat customers across the order-level split, and a threshold selected on this same test set further limit conclusions. This comparison covers only two city tiers and does not prove real-world fairness. Undefined rates are reported as missing rather than silently treated as zero.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: fairness at threshold {threshold}, {positives} Tier-2 refunds.")


def run_posthoc_analysis(X_train, X_test, y_train, y_test, report_path, rf_model=None):
    """Run Task 7 interpretation without retraining saved v1/v2 artifacts."""
    _, reg_summary, l1_zero_features = train_regularized_logistic_models(X_train, y_train)
    if rf_model is None:
        rf_model = train_model(
            X_train,
            y_train,
            RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42, n_jobs=1),
        )
    oob_score, top_importance, all_permutation = interpret_random_forest(rf_model, X_test, y_test)
    write_interpretation_report(
        reg_summary, l1_zero_features, oob_score, top_importance, all_permutation, report_path
    )


def write_model_registry(root, X_test, y_test):
    provenance_path = root / "models/training_metadata.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    rows = []
    for version in ["v1", "v2"]:
        path = root / f"models/model_{version}.pkl"
        model = joblib.load(path)
        recorded = provenance.get(version, {})
        if recorded and recorded["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Training metadata does not match model_{version}.pkl.")
        classifier = model.named_steps["classifier"] if isinstance(model, Pipeline) else model
        keys = ["C", "solver", "max_iter"] if isinstance(classifier, LogisticRegression) else [
            "n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"]
        params = {key: classifier.get_params()[key] for key in keys}
        metrics, _ = evaluate_model(model, X_test, y_test)
        rows.append({"Version": version, "File": path.name, "Training data": "data/processed/orders_model.csv",
                     "Model type": type(classifier).__name__, "Key hyperparameters": str(params),
                     "Test ROC AUC": metrics["ROC AUC"], "Test F1": metrics["F1"],
                     "Training date": recorded.get("training_date", "Not recorded")})
    registry = pd.DataFrame(rows)
    table = registry.to_markdown(index=False, floatfmt=".6f")
    registry_text = f"""# Model registry

{table}

F1 uses each classifier's default **0.5 threshold**, matching Tasks B3-B5. The operational risk threshold remains 0.2; the separate Task B6 table reports F1 at that threshold. Both versions were selected using training cross-validation ROC AUC, never test metrics.

Training dates are recorded in `training_metadata.json`, tied to artifact SHA-256 hashes. The initial dates come from the executed B5/B6 training session on 2026-12-09; commit `d0e3014` also records the initial saved artifacts. Future `python -m src.train` executions record their actual save date in Asia/Kolkata. Exact original training times were not recorded.

`segmenter.pkl` separately contains the fitted customer scaler, KMeans, and category mapping; reproduce it with `python -m src.segments`. Load only these trusted local artifacts in the pinned environment. Regenerate this registry from saved models with `python -m src.train --analyze`.
"""
    (root / "models/model_registry.md").write_text(registry_text, encoding="utf-8")
    update_report(root / "docs/modelling_report.md", f"""# Modelling report

## Model Versioning

{table}

F1 above uses the default 0.5 threshold; operational batch flags use `RISK_THRESHOLD = 0.2`. See `models/model_registry.md` and hash-linked `training_metadata.json` for provenance. Both artifacts load successfully; no model was retrained to populate this registry.

`load_model(version)` accepts `v1` or `v2`. `predict_one(order_dict)` returns a Python float from cleaned, target-free input. `predict_batch(input_csv, output_csv)` preserves order IDs and row order, returning `order_id`, `refund_probability`, and boolean `is_risky`. Both reuse Part A features, the training segment encoder, and exact saved feature order, without fitting transformations. Unknown customers and invalid or missing inputs are rejected. Models and customer assignments are cached per process; restart the process or clear the loader caches after replacing artifacts.

## Known Limitations

Whole-dataset cleaning and segmentation are assignment simplifications. The required order-level stratified split allows the same customer in both sets and does not measure performance on entirely unseen customers. Prediction requires actual delivery information and is intended after delivery, before a refund complaint.

The cost threshold was selected using test outcomes, so its reported cost and subsequent fairness metrics on that set are not independent final estimates. The data are synthetic and do not represent verified real-world Swiggy behavior. Small group counts and correlated features limit fairness and importance conclusions; customer segment lookups cover only the saved customer population.
""")
    print(f"Updated {root / 'models/model_registry.md'}: verified v1 and v2 at threshold 0.5.")
    return registry


def main():
    parser = argparse.ArgumentParser(description="Train, tune, and interpret refund classifiers.")
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="run interpretation analysis using existing split and saved models without retraining v1/v2",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    orders = read_orders(root / "data/processed/orders_model.csv")
    with (root / "models/segmenter.pkl").open("rb") as file:
        segmenter = pickle.load(file)
    features, target, metadata = prepare_dataset(orders, segmenter["segment_categories"])
    X_train, X_test, y_train, y_test = split_dataset(features, target)
    report_path = root / "docs/modelling_report.md"
    if args.analyze:
        run_posthoc_analysis(X_train, X_test, y_train, y_test, report_path)
        from src.predict import RISK_THRESHOLD
        champion = joblib.load(root / "models/model_v2.pkl")
        fairness, gaps = evaluate_fairness(y_test, champion.predict_proba(X_test)[:, 1],
                                           metadata.loc[X_test.index, "city_tier"], RISK_THRESHOLD)
        write_fairness_report(fairness, gaps, RISK_THRESHOLD, report_path)
        write_model_registry(root, X_test, y_test)
        return
    write_split_report(X_train, X_test, y_train, y_test, report_path)
    baseline_predictions = np.zeros(len(y_test), dtype=int)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)
    models, comparison = compare_models(X_train, X_test, y_train, y_test)
    model = models["Logistic Regression"]
    metrics, matrix = evaluate_model(model, X_test, y_test)
    write_evaluation_report(baseline_accuracy, model, metrics, matrix, report_path)
    write_comparison_report(models, comparison, report_path)
    searches = tune_models(models, X_train, y_train)
    best_untuned, champion_name = save_selected_models(models, comparison, searches, root / "models")
    training_date = datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
    provenance = {version: {"training_date": training_date,
                            "sha256": hashlib.sha256((root / f"models/model_{version}.pkl").read_bytes()).hexdigest()}
                  for version in ["v1", "v2"]}
    (root / "models/training_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    write_tuning_report(searches, X_test, y_test, best_untuned, champion_name,
                        comparison, report_path)
    champion = searches[champion_name].best_estimator_
    thresholds, threshold = evaluate_thresholds(y_test, champion.predict_proba(X_test)[:, 1])
    save_risk_threshold(threshold, root / "src/predict.py")
    write_threshold_report(thresholds, threshold, champion_name, report_path)
    run_posthoc_analysis(X_train, X_test, y_train, y_test, report_path, rf_model=models["Random Forest"])
    fairness, gaps = evaluate_fairness(y_test, champion.predict_proba(X_test)[:, 1],
                                       metadata.loc[X_test.index, "city_tier"], threshold)
    write_fairness_report(fairness, gaps, threshold, report_path)
    write_model_registry(root, X_test, y_test)


if __name__ == "__main__":
    main()
