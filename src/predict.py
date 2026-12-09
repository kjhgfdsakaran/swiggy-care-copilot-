"""Predict post-delivery refund risk from cleaned orders."""

import argparse
import pickle
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features import build_features
from src.train import prepare_model_features

RISK_THRESHOLD = 0.2
ROOT = Path(__file__).resolve().parents[1]
REQUIRED_ORDER_COLUMNS = [
    "order_id", "customer_id", "order_date", "order_hour", "city", "city_tier",
    "cuisine_category", "membership_level", "payment_mode", "weather", "items_count",
    "order_value_inr", "delivery_distance_km", "promised_eta_min", "actual_delivery_min",
    "restaurant_rating", "customer_age", "customer_tenure_days", "orders_last_90d",
    "avg_order_value_inr", "is_high_value_order",
]


@lru_cache(maxsize=2)
def load_model(version):
    if version not in ("v1", "v2"):
        raise ValueError("Unsupported model version; choose 'v1' or 'v2'.")
    return joblib.load(ROOT / f"models/model_{version}.pkl")


@lru_cache(maxsize=1)
def load_customer_segments():
    customers = pd.read_csv(ROOT / "data/processed/customer_segments.csv")
    if customers.customer_id.isna().any() or not customers.customer_id.is_unique:
        raise ValueError("Saved customer segments must have unique, nonmissing customer IDs.")
    with (ROOT / "models/segmenter.pkl").open("rb") as file:
        categories = pickle.load(file)["segment_categories"]
    if not customers.segment.isin(categories).all():
        raise ValueError("Saved customer segments contain invalid categories.")
    return customers.set_index("customer_id")["segment"], categories


def prepare_prediction_features(orders, model):
    missing = sorted(set(REQUIRED_ORDER_COLUMNS) - set(orders.columns))
    if missing:
        raise ValueError(f"Missing required cleaned-order fields: {', '.join(missing)}.")
    if orders.empty or not orders.columns.is_unique:
        raise ValueError("Supply at least one order with unique column names.")
    orders = orders[REQUIRED_ORDER_COLUMNS].copy()
    if orders.isna().any().any():
        raise ValueError("Cleaned-order fields must not contain missing values.")
    for column in ["order_id", "customer_id", "city"]:
        if not orders[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{column} must contain nonempty strings.")
    if not orders.order_id.is_unique:
        raise ValueError("Order IDs must be unique within a prediction batch.")
    if not pd.api.types.is_bool_dtype(orders.is_high_value_order):
        raise ValueError("is_high_value_order must be boolean.")
    segments, categories = load_customer_segments()
    assigned = orders.customer_id.map(segments)
    if assigned.isna().any():
        unknown = orders.loc[assigned.isna(), "customer_id"].unique().tolist()
        raise ValueError(f"Unknown customer_id values: {unknown}.")
    features = build_features(orders)
    features["segment"] = assigned
    features = prepare_model_features(features, categories)
    if not orders.order_hour.between(0, 23).all() or not (orders.order_hour % 1 == 0).all():
        raise ValueError("order_hour must contain whole hours from 0 to 23.")
    nonnegative = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "customer_age",
                   "customer_tenure_days", "orders_last_90d", "avg_order_value_inr"]
    if (features[nonnegative] < 0).any().any() or not orders.restaurant_rating.between(0, 5).all():
        raise ValueError("Order amounts, distances, ages and durations must be nonnegative; ratings must be in [0, 5].")
    if set(features.columns) != set(model.feature_names_in_):
        raise ValueError("Saved model features do not match the prediction schema.")
    return features.loc[:, model.feature_names_in_]


def predict_one(order_dict):
    if not isinstance(order_dict, dict):
        raise ValueError("order_dict must be a dictionary of cleaned-order fields.")
    model = load_model("v2")
    features = prepare_prediction_features(pd.DataFrame([order_dict]), model)
    return float(model.predict_proba(features)[0, 1])


def predict_batch(input_csv, output_csv):
    orders = pd.read_csv(input_csv)
    model = load_model("v2")
    features = prepare_prediction_features(orders, model)
    probabilities = model.predict_proba(features)[:, 1]
    results = pd.DataFrame({"order_id": orders.order_id,
                            "refund_probability": probabilities,
                            "is_risky": probabilities >= RISK_THRESHOLD})
    output_path = Path(output_csv).resolve()
    protected = {ROOT / "data/processed" / name for name in [
        "orders_clean.csv", "orders_features.csv", "orders_model.csv", "customer_segments.csv"]}
    if (output_path.is_relative_to(ROOT / "data/raw") or output_path == Path(input_csv).resolve()
            or output_path in protected):
        raise ValueError("Prediction output must not overwrite the input or existing project datasets.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def main():
    parser = argparse.ArgumentParser(description="Predict cleaned orders using the saved champion.")
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    results = predict_batch(args.input_csv, args.output_csv)
    print(f"Saved {len(results)} refund probabilities and risk flags to {args.output_csv}.")


if __name__ == "__main__":
    main()
