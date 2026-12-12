"""Read, audit, and clean project orders."""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read_orders(path):
    """Read orders from CSV."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read tickets from CSV."""
    return pd.read_csv(path)


def clean_orders(df):
    """Return a cleaned copy, retaining order values and flagging IQR outliers."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(keep="first")
    if "order_id" in cleaned and cleaned["order_id"].duplicated().any():
        raise ValueError("Conflicting order_id values remain after exact duplicate removal.")
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")
    for column in ["restaurant_rating", "customer_age"]:
        observed = cleaned[column].dropna()
        if observed.empty or not pd.api.types.is_numeric_dtype(observed):
            raise ValueError(f"Cannot calculate a finite median for {column}.")
        median = observed.median()
        if not np.isfinite(median):
            raise ValueError(f"Cannot calculate a finite median for {column}.")
        cleaned[column] = cleaned[column].fillna(median)

    q1, q3 = cleaned["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )
    return cleaned


def audit_orders(df):
    """Return raw-data and deduplicated order statistics."""
    unique = df.drop_duplicates()
    raw_rate = df["refund_requested"].mean() * 100
    unique_rate = unique["refund_requested"].mean() * 100
    raw_refunds = df["refund_requested"].sum()
    unique_refunds = unique["refund_requested"].sum()

    return {
        "shape": df.shape,
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "descriptive_statistics": df.describe(),
        "unique_order_ids": df["order_id"].nunique(),
        "unique_customer_ids": df["customer_id"].nunique(),
        "refund_counts_raw": {
            "refund": raw_refunds,
            "non_refund": len(df) - raw_refunds,
        },
        "refund_percentage_raw": raw_rate,
        "deduplicated_rows": len(unique),
        "refund_counts_deduplicated": {
            "refund": unique_refunds,
            "non_refund": len(unique) - unique_refunds,
        },
        "refund_percentage_deduplicated": unique_rate,
    }


def update_report(report_path, report):
    """Replace supplied Markdown sections, preserving other headings and notes."""
    report_path = Path(report_path)
    heading_pattern = r"(?=^#{2,6} )"
    generated = re.split(heading_pattern, report, flags=re.MULTILINE)
    existing = (report_path.read_text(encoding="utf-8") if report_path.exists()
                else generated[0] or "# Data Audit\n")
    sections = re.split(heading_pattern, existing, flags=re.MULTILINE)
    owned_headings = {section.partition("\n")[0] for section in generated[1:]}
    headings = [section.partition("\n")[0] for section in sections]
    insert_at = max((index + 1 for index, heading in enumerate(headings)
                     if heading in owned_headings), default=len(sections))
    # Insert backwards to keep missing generated sections in their intended order.
    for section in reversed(generated[1:]):
        heading = section.partition("\n")[0]
        if heading in headings:
            insert_at = headings.index(heading)
            sections[insert_at] = section
        else:
            sections.insert(insert_at, section)
            headings.insert(insert_at, heading)
    report_path.write_text("\n\n".join(section.rstrip() for section in sections) + "\n",
                           encoding="utf-8")


def write_audit_report(orders_path, tickets_path, report_path):
    """Write the data audit and print a short completion message."""
    orders, tickets = read_orders(orders_path), read_tickets(tickets_path)
    audit = audit_orders(orders)
    overview = pd.Series({
        "Orders rows": len(orders), "Orders columns": orders.shape[1],
        "Tickets rows": len(tickets), "Tickets columns": tickets.shape[1],
        "Unique order IDs": audit["unique_order_ids"],
        "Unique customer IDs": audit["unique_customer_ids"],
    }, name="Value").to_frame()
    types = pd.Series(audit["data_types"], name="Data type").to_frame()
    missing = pd.Series(audit["missing_values"], name="Missing values").to_frame()
    stats = audit["descriptive_statistics"].T.rename(columns={
        "25%": "Q1", "50%": "Median", "75%": "Q3"
    })
    refunds = pd.DataFrame({
        "Rows": [len(orders), audit["deduplicated_rows"]],
        "Refund": [audit["refund_counts_raw"]["refund"],
                   audit["refund_counts_deduplicated"]["refund"]],
        "Non-refund": [audit["refund_counts_raw"]["non_refund"],
                       audit["refund_counts_deduplicated"]["non_refund"]],
        "Refund percentage": [audit["refund_percentage_raw"],
                              audit["refund_percentage_deduplicated"]],
    }, index=["Raw rows", "After exact-row deduplication"])
    refunds["Refund percentage"] = refunds["Refund percentage"].map(lambda x: f"{x:.3f}%")

    references_match = (
        orders.shape == (4080, 21)
        and tickets.shape == (900, 4)
        and audit["duplicate_rows"] == 80
        and audit["unique_order_ids"] == 4000
        and audit["unique_customer_ids"] == 1048
        and audit["missing_values"]["restaurant_rating"] == 169
        and audit["missing_values"]["customer_age"] == 195
        and audit["refund_counts_deduplicated"]["refund"] == 427
        and round(audit["refund_percentage_deduplicated"], 3) == 10.675
    )
    reference_note = "All checked values match." if references_match else "Some values differ; see the tables above."

    report = f"""# Data Audit

## Dataset Overview

{overview.to_markdown()}

All datasets are synthetic. Assignment reference comparison: {reference_note}

## Column Data Types

{types.to_markdown()}

## Missing Values

{missing.to_markdown()}

## Duplicate Records

| Measure | Count |
|---|---:|
| Raw exact duplicate rows | {audit['duplicate_rows']} |
| Rows after exact-row deduplication | {audit['deduplicated_rows']} |

## Descriptive Statistics

Statistics describe raw orders and include count, mean, standard deviation, minimum, quartiles, and maximum.

{stats.to_markdown()}

## Refund Distribution

The raw row includes duplicates; the second row is after exact-row deduplication.

{refunds.to_markdown()}

## Initial Observations

- Missing values are present in restaurant_rating ({missing.loc['restaurant_rating', 'Missing values']}) and customer_age ({missing.loc['customer_age', 'Missing values']}).
- Exact-row deduplication removes {audit['duplicate_rows']} rows.
- The deduplicated refund rate is {audit['refund_percentage_deduplicated']:.3f}%.

## Versions Used

- Python: {sys.version.split()[0]}
- NumPy: {np.__version__}
- pandas: {pd.__version__}

Reproduce this report with `python -m src.data --audit`.
"""
    update_report(report_path, report)
    print(f"Updated {report_path}: orders {orders.shape}, tickets {tickets.shape}, "
          f"{audit['duplicate_rows']} exact duplicates.")


def write_cleaning_report(orders, cleaned, report_path):
    """Update the cleaning section while preserving other audit findings."""
    unique = orders.drop_duplicates(keep="first")
    medians = unique[["restaurant_rating", "customer_age"]].median()
    missing = pd.DataFrame({
        "Before cleaning": orders.isna().sum(),
        "After deduplication": unique.isna().sum(),
        "After cleaning": cleaned[orders.columns].isna().sum(),
    })
    q1, q3 = unique["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    section = f"""## Data Cleaning

Part A, Task 5. The input DataFrame is copied before cleaning.

| Measure | Result |
|---|---:|
| Shape before cleaning (rows, columns) | {orders.shape} |
| Shape after cleaning (rows, columns) | {cleaned.shape} |
| Exact duplicates removed | {len(orders) - len(unique)} |
| Unique order IDs after cleaning | {cleaned['order_id'].nunique()} |
| Order IDs are unique | {cleaned['order_id'].is_unique} |

Exact duplicates are removed with `drop_duplicates(keep="first")` before calculating medians or IQR fences. `order_date` is converted to datetime with the explicit format `%d-%m-%Y`.

### Median Imputation

| Column | Median used | Reason for choosing median |
|---|---:|---|
| restaurant_rating | {medians['restaurant_rating']} | Represents a typical rating and is resistant to unusually low or high ratings. |
| customer_age | {medians['customer_age']} | Represents a typical age and is resistant to extreme ages or a skewed age distribution. |

Only missing values are filled; existing ratings and ages are retained. Cleaning raises `ValueError` if a finite median cannot be calculated or conflicting order IDs remain after exact-row deduplication.

### Missing Values After Cleaning

{missing.to_markdown()}

Total missing values: {orders.isna().sum().sum()} before cleaning, {unique.isna().sum().sum()} after deduplication, and {cleaned.isna().sum().sum()} after cleaning. The new boolean column `is_high_value_order` has {cleaned['is_high_value_order'].isna().sum()} missing values.

### Order Value Outliers

| Measure | Value |
|---|---:|
| Q1 | {q1} |
| Q3 | {q3} |
| IQR = Q3 - Q1 | {iqr} |
| Lower fence = Q1 - 1.5 * IQR | {q1 - 1.5 * iqr} |
| Upper fence = Q3 + 1.5 * IQR | {q3 + 1.5 * iqr} |
| Flagged orders | {cleaned['is_high_value_order'].sum()} |

`is_high_value_order` is True for values strictly below the lower fence or strictly above the upper fence, including either tail despite the column name. Values on the fences are False.

All outliers and their original order values are kept. Unusually large orders can represent large baskets or premium purchases; an IQR flag alone is not evidence of an error. Only exact duplicate rows are removed, preserving genuine orders for later analysis.

Calculating cleaning statistics on the entire deduplicated dataset is a known simplification of this assignment. For later predictive modeling, fit medians and IQR fences on the training data only and apply them unchanged to validation and test data to avoid data leakage.

Reproduce with `python -m src.data --clean`. The cleaned data is saved to `data/processed/orders_clean.csv` without an index; dates are stored as ISO date strings in CSV and remain datetime values in the returned DataFrame.
"""
    update_report(report_path, section)
    print(f"Updated {report_path}: removed {len(orders) - len(unique)} duplicates, "
          f"retained {cleaned['is_high_value_order'].sum()} flagged orders.")


def main():
    parser = argparse.ArgumentParser(description="Audit and clean the synthetic orders dataset.")
    parser.add_argument("--audit", action="store_true", help="write docs/data_audit.md")
    parser.add_argument("--clean", action="store_true", help="write cleaned orders and update the audit")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report_path = root / "docs/data_audit.md"
    if args.audit:
        write_audit_report(root / "data/raw/orders.csv", root / "data/raw/tickets.csv",
                           report_path)
    if args.clean:
        orders = read_orders(root / "data/raw/orders.csv")
        cleaned = clean_orders(orders)
        output_path = root / "data/processed/orders_clean.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(output_path, index=False)
        print(f"Saved {output_path}: shape {cleaned.shape}, "
              f"{cleaned.isna().sum().sum()} missing values.")
        write_cleaning_report(orders, cleaned, report_path)


if __name__ == "__main__":
    main()
