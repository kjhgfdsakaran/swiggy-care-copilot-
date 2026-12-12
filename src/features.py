"""Build order features. Run with python -m src.features."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import read_orders, update_report


# Fixed categories from src/generate_data.py, which must not be imported or rerun.
ONE_HOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Return a new DataFrame with order features, with or without a target."""
    features = df.copy()
    membership_codes = {"Basic": 0, "Silver": 1, "Gold": 2}
    for column, values in {"membership_level": list(membership_codes), **ONE_HOT_CATEGORIES}.items():
        if column not in features or not features[column].isin(values).all():
            raise ValueError(f"{column} has missing or unsupported categories; expected {values}.")
    for column in ["actual_delivery_min", "promised_eta_min", "order_value_inr",
                   "items_count", "delivery_distance_km"]:
        values = features.get(column)
        if (values is None or not pd.api.types.is_numeric_dtype(values)
                or values.isna().any() or not np.isfinite(values).all()):
            raise ValueError(f"{column} must contain finite numeric values.")
    for column in ["promised_eta_min", "items_count"]:
        if (features[column] <= 0).any():
            raise ValueError(f"{column} must be positive.")

    features["order_date"] = pd.to_datetime(features["order_date"])
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.day_of_week
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    features["delay_min"] = features["actual_delivery_min"] - features["promised_eta_min"]
    features["delay_ratio"] = features["delay_min"] / features["promised_eta_min"]
    features["value_per_item"] = features["order_value_inr"] / features["items_count"]
    if not np.isfinite(features[["delay_min", "delay_ratio", "value_per_item"]]).all().all():
        raise ValueError("Derived features must be finite; check delivery times, value and item count.")
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"], bins=[-float("inf"), 3, 6, float("inf")],
        labels=["Short", "Medium", "Long"], right=True, include_lowest=True,
    )
    features["membership_level_code"] = features["membership_level"].map(membership_codes)

    categories = features[list(ONE_HOT_CATEGORIES)].copy()
    for column, values in ONE_HOT_CATEGORIES.items():
        categories[column] = pd.Categorical(categories[column], categories=values)
    encoded = pd.get_dummies(categories, dtype=int)
    return pd.concat([features, encoded], axis=1)


def write_feature_report(orders, features, report_path):
    """Replace the feature section while preserving other audit sections."""
    encoded_columns = "\n".join(
        f"| {column} | " + ", ".join(f"`{column}_{value}`" for value in values) + " |"
        for column, values in ONE_HOT_CATEGORIES.items()
    )
    section = f"""## Feature Engineering

Part A, Task 6. `build_features(df)` copies the cleaned orders and retains all original columns, including `order_id`, `customer_id`, and `refund_requested` when present. The target is optional, so the same function supports a single order for prediction.

Missing or unsupported categories, nonfinite numeric inputs or derived results, and nonpositive promised ETA or item counts raise `ValueError`. Negative delivery delays remain valid.

| Measure | Result |
|---|---:|
| Input shape (rows, columns) | {orders.shape} |
| Final dataset shape (rows, columns) | {features.shape} |
| New feature columns | {features.shape[1] - orders.shape[1]} |
| Missing values after feature engineering | {features.isna().sum().sum()} |

### Feature Definitions

`order_date` is converted from the cleaned CSV's ISO date strings to datetime; datetime inputs are also supported.

| Feature | Definition |
|---|---|
| order_month | Calendar month, from 1 to 12. |
| order_dayofweek | Day of the week, Monday = 0 through Sunday = 6. |
| is_weekend | Boolean: True for Saturday or Sunday. |
| delay_min | actual_delivery_min - promised_eta_min; negative values represent early deliveries and are retained. |
| delay_ratio | delay_min / promised_eta_min, retaining negative ratios. |
| value_per_item | order_value_inr / items_count. |
| distance_band | Distance category created with pd.cut(): Short, Medium, or Long. |
| membership_level_code | Explicit ordinal mapping: Basic = 0, Silver = 1, Gold = 2. |

Distance bin edges are negative infinity, 3, 6, and positive infinity, in kilometres. The right-inclusive bands are Short for distances <= 3, Medium for 3 < distance <= 6, and Long for distances > 6; every cleaned order has a band.

Alphabetical encoding orders the labels as Basic, Gold, Silver, which would assign Gold a lower code than Silver. This contradicts the membership hierarchy, so the explicit mapping Basic = 0, Silver = 1, Gold = 2 is used.

### One-Hot Encoding

`pandas.get_dummies()` creates integer 0/1 columns while retaining the original categorical columns. Each column is 1 exactly when its category matches the order, so each group sums to one for the generator's categories. Fixed categories from the original generator keep the encoded columns and their order identical for the full dataset and a single order, including categories absent from that input.

| Original column | New encoded feature columns |
|---|---|
{encoded_columns}

### Scaling and Assignment Simplifications

No feature scaling is performed. For future modeling, fit scaling parameters only on training data and apply the fitted transformation unchanged to validation, test, and prediction data; fitting on the entire dataset would leak information about held-out data into training.

Whole-dataset cleaning statistics and the assignment's planned use of whole-dataset customer segmentation statistics are known simplifications. Customer segmentation is not implemented in this task; for a leakage-safe predictive evaluation, learned preprocessing and segmentation statistics should be fitted only on training data.

Reproduce with `python -m src.features`, which reads `data/processed/orders_clean.csv` and saves `data/processed/orders_features.csv` without a DataFrame index.
"""
    update_report(report_path, section)
    print(f"Updated {report_path}: {features.shape[1] - orders.shape[1]} new feature columns.")


def main():
    root = Path(__file__).resolve().parents[1]
    orders = read_orders(root / "data/processed/orders_clean.csv")
    features = build_features(orders)
    output_path = root / "data/processed/orders_features.csv"
    features.to_csv(output_path, index=False)
    print(f"Saved {output_path}: shape {features.shape}, "
          f"{features.isna().sum().sum()} missing values.")
    write_feature_report(orders, features, root / "docs/data_audit.md")


if __name__ == "__main__":
    main()
