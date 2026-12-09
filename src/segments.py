"""Cluster unique customers. Run with python -m src.segments."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import read_orders, update_report


CLUSTER_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def segment_customers(orders):
    """Return customer assignments, order assignments, K metrics and fitted objects."""
    if orders["customer_id"].isna().any():
        raise ValueError("customer_id must not be missing.")
    if (orders.groupby("customer_id")[CLUSTER_FEATURES].nunique(dropna=False) > 1).any().any():
        raise ValueError("Clustering attributes must be consistent within each customer.")
    customers = (orders[["customer_id", *CLUSTER_FEATURES]].drop_duplicates("customer_id")
                 .sort_values("customer_id").reset_index(drop=True))
    if not np.isfinite(customers[CLUSTER_FEATURES]).all().all():
        raise ValueError("Clustering features must be finite and nonmissing.")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[CLUSTER_FEATURES])
    candidates, scores = {}, []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
        candidates[k] = model
        scores.append({"K": k, "Inertia": model.inertia_,
                       "Silhouette": silhouette_score(scaled, model.labels_)})
    metrics = pd.DataFrame(scores).set_index("K")
    selected_k = int(metrics["Silhouette"].idxmax())
    inertia = metrics["Inertia"]
    elbow_k = int((inertia.shift(1) - 2 * inertia + inertia.shift(-1)).idxmax())
    if selected_k != elbow_k:
        raise ValueError("Silhouette and inertia elbow disagree; review K before assigning segments.")
    model = candidates[selected_k]
    customers["segment_id"] = model.labels_

    means = customers.groupby("segment_id")[CLUSTER_FEATURES].mean()
    overall = customers[CLUSTER_FEATURES].mean()
    names = {}
    for label, profile in means.iterrows():
        if profile["avg_order_value_inr"] > overall["avg_order_value_inr"]:
            names[label] = "High-value regulars"
        elif profile["orders_last_90d"] > overall["orders_last_90d"]:
            names[label] = "Frequent loyal customers"
        else:
            names[label] = "Occasional newer customers"
    if len(set(names.values())) != selected_k:
        raise ValueError("Segment profiles need distinct business names; review the calculated means.")
    customers["segment"] = customers["segment_id"].map(names)
    assignments = customers.set_index("customer_id")
    orders_model = orders.copy()
    orders_model["segment"] = orders_model["customer_id"].map(assignments["segment"])
    artifact = {"scaler": scaler, "kmeans": model, "features": CLUSTER_FEATURES,
                "segment_names": names, "segment_categories": sorted(names.values())}
    return customers, orders_model, metrics, artifact


def segment_profiles(customers, orders_model):
    """Average customer attributes once per customer; calculate refunds per order."""
    profiles = customers.groupby("segment").agg(
        customers=("customer_id", "size"),
        mean_orders_last_90d=("orders_last_90d", "mean"),
        mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
        mean_customer_tenure_days=("customer_tenure_days", "mean"),
    )
    profiles["order_refund_percentage"] = orders_model.groupby("segment")["refund_requested"].mean() * 100
    return profiles


def write_segment_report(customers, orders_model, metrics, artifact, report_path):
    selected_k = artifact["kmeans"].n_clusters
    previous = metrics.loc[selected_k - 1, "Inertia"]
    chosen = metrics.loc[selected_k, "Inertia"]
    following = metrics.loc[selected_k + 1, "Inertia"]
    profiles = segment_profiles(customers, orders_model)
    report = f"""# Modelling report

## Customer Segmentation

Part B, Task 1. Cluster {len(customers)} unique customers using only `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`, standardized with `StandardScaler`. These attributes are constant within each customer in the supplied data; inconsistent customer records are rejected. `refund_requested` is never a clustering feature or a criterion for choosing K or naming segments.

### K Comparison

KMeans uses `random_state=42` and `n_init=10` for every candidate. Inertia is within-cluster squared distance on standardized features; silhouette measures separation (higher is better).

{metrics.to_markdown(floatfmt=".6f")}

### Selected K

Choose **K={selected_k}**, which has the highest silhouette score ({metrics.loc[selected_k, 'Silhouette']:.6f}) and the strongest inertia elbow, measured by the largest reduction in successive inertia improvements. Inertia drops by {previous - chosen:.3f} from K={selected_k - 1} to K={selected_k}, but only by {chosen - following:.3f} for the next cluster. Both metrics therefore support this choice; the code stops for review if their preferred K values disagree.

### Customer Segment Profiles

{profiles.to_markdown(floatfmt=".6f")}

Customer counts and attribute averages use unique customers, so frequent purchasers do not receive extra weight. Refund percentages use all orders assigned to each segment. Business names follow the calculated profiles: above-average basket value identifies high-value regulars; above-average frequency identifies frequent loyal customers; the remaining lower-frequency group has the shortest mean tenure and is named occasional newer customers.

Every order receives its customer's segment: `orders_model.csv` has shape {orders_model.shape}, with {orders_model['segment'].isna().sum()} missing segment assignments. The original order columns, order sequence, and values are retained.

### Segmentation Reproduction and Scope

Run `python -m src.segments`. Outputs are `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, and `models/segmenter.pkl`; the pickle contains the fitted scaler, KMeans model, input feature names, and label/name mapping. Only load this locally generated trusted pickle. scikit-learn version: {sklearn.__version__}.

Fitting segmentation on all customers before the supervised split is an assignment-mandated simplification, as is Part A's whole-dataset cleaning. It is unsupervised but still exposes held-out feature distributions; a production evaluation would fit these learned transformations on training data only. This exception does not apply to the predictive model's scaler.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: selected K={selected_k}, {len(customers)} customers.")


def main():
    root = Path(__file__).resolve().parents[1]
    orders = read_orders(root / "data/processed/orders_features.csv")
    customers, orders_model, metrics, artifact = segment_customers(orders)
    customers.to_csv(root / "data/processed/customer_segments.csv", index=False)
    orders_model.to_csv(root / "data/processed/orders_model.csv", index=False)
    with (root / "models/segmenter.pkl").open("wb") as file:
        pickle.dump(artifact, file)
    write_segment_report(customers, orders_model, metrics, artifact, root / "docs/modelling_report.md")
    print(f"Saved customer_segments.csv {customers.shape}, orders_model.csv {orders_model.shape}, and models/segmenter.pkl.")


if __name__ == "__main__":
    main()
