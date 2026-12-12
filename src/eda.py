"""Exploratory analysis of the raw synthetic orders."""

from pathlib import Path

import pandas as pd

from src.data import read_orders, update_report


def main():
    root = Path(__file__).resolve().parents[1]
    orders = read_orders(root / "data/raw/orders.csv")
    columns = ["order_value_inr", "delivery_distance_km",
               "actual_delivery_min", "restaurant_rating"]

    # pandas quantiles and skew ignore missing values in each column.
    summary = orders[columns].quantile([0, 0.25, 0.5, 0.75, 1]).T
    summary.columns = ["Minimum", "Q1", "Median", "Q3", "Maximum"]
    skew = orders[columns].skew().sort_values(key=abs, ascending=False)

    outliers = summary[["Q1", "Q3"]].copy()
    outliers["IQR"] = outliers["Q3"] - outliers["Q1"]
    outliers["Lower fence"] = outliers["Q1"] - 1.5 * outliers["IQR"]
    outliers["Upper fence"] = outliers["Q3"] + 1.5 * outliers["IQR"]
    outlier_flags = ((orders[columns] < outliers["Lower fence"])
                     | (orders[columns] > outliers["Upper fence"]))
    outliers["Outlier count"] = outlier_flags.sum()

    correlations = (orders.corr(numeric_only=True)["refund_requested"]
                    .drop("refund_requested")
                    .sort_values(key=abs, ascending=False)
                    .to_frame("Pearson correlation"))
    refund_rates = {}
    for column in ["city_tier", "payment_mode", "weather"]:
        refund_rates[column] = orders.groupby(column)["refund_requested"].agg(
            orders="count", refunds="sum", refund_percentage="mean"
        ).assign(refund_percentage=lambda table: table["refund_percentage"] * 100)

    top_skew = skew.index[0]
    if pd.isna(skew.iloc[0]):
        skew_explanation = "Skewness is undefined for this column."
    elif skew.iloc[0] > 0:
        skew_explanation = "Positive skewness indicates a longer upper tail."
    elif skew.iloc[0] < 0:
        skew_explanation = "Negative skewness indicates a longer lower tail."
    else:
        skew_explanation = "Zero skewness indicates no directional skew in this summary."
    findings = [
        f"- {top_skew} has the largest absolute skewness ({skew.iloc[0]:.3f}) among the four measures.",
        f"- {outlier_flags.sum().sum()} outlier flags across {outlier_flags.any(axis=1).sum()} distinct raw rows fall outside the IQR fences across the four measures; none were removed. A row can be flagged in more than one column.",
        f"- The strongest numeric association with refund_requested by absolute Pearson correlation is {correlations.index[0]} ({correlations.iloc[0, 0]:.3f}).",
    ]
    findings_text = "\n".join(findings)

    report = f"""# Exploratory Data Analysis

This analysis uses raw orders before cleaning, including duplicate rows. Pandas excludes missing values from the applicable summaries, skew, correlations, and group calculations. Outliers are reported but not removed.

## Five-number Summary

{summary.to_markdown()}

## Skewness

{skew.to_frame('Skewness').to_markdown()}

The column with the largest absolute skewness is {top_skew} ({abs(skew.iloc[0]):.3f}).

For {top_skew}, the median is {summary.loc[top_skew, 'Median']:g}, while values range from {summary.loc[top_skew, 'Minimum']:g} to {summary.loc[top_skew, 'Maximum']:g}. {skew_explanation}

## Outlier Analysis

{outliers.to_markdown()}

## Correlation Analysis

Pearson correlations with refund_requested, sorted by absolute magnitude:

{correlations.to_markdown()}

## Refund Rates

Refund percentage is the group mean of the binary refund_requested column multiplied by 100.

""" + "\n\n".join(
        f"### {column}\n\n{table.to_markdown()}"
        for column, table in refund_rates.items()
    ) + f"""

## Key Findings

{findings_text}
"""

    report_path = root / "docs/eda_findings.md"
    update_report(report_path, report)
    print(f"Updated {report_path}: {len(orders)} rows, {top_skew} has the largest "
          f"absolute skewness ({abs(skew.iloc[0]):.3f}).")


if __name__ == "__main__":
    main()
