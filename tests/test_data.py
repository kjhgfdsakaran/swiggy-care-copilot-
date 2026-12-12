from pathlib import Path

import pandas as pd
import pytest

import src.data as data
from src.data import audit_orders, clean_orders, read_orders, read_tickets, write_audit_report
from src.features import build_features, write_feature_report


ROOT = Path(__file__).resolve().parents[1]


def test_readers_return_dataframes():
    assert isinstance(read_orders(ROOT / "data/raw/orders.csv"), pd.DataFrame)
    assert isinstance(read_tickets(ROOT / "data/raw/tickets.csv"), pd.DataFrame)


def test_dataset_shapes_and_order_counts():
    orders = read_orders(ROOT / "data/raw/orders.csv")
    tickets = read_tickets(ROOT / "data/raw/tickets.csv")
    assert orders.shape == (4080, 21)
    assert tickets.shape == (900, 4)
    assert orders.duplicated().sum() == 80
    assert orders["order_id"].nunique() == 4000


def test_audit_fields_and_missing_values():
    audit = audit_orders(read_orders(ROOT / "data/raw/orders.csv"))
    assert {
        "shape", "data_types", "missing_values", "duplicate_rows",
        "descriptive_statistics", "unique_order_ids", "unique_customer_ids",
        "refund_counts_raw", "refund_percentage_raw", "deduplicated_rows",
        "refund_counts_deduplicated", "refund_percentage_deduplicated",
    } <= audit.keys()
    assert audit["missing_values"]["restaurant_rating"] == 169
    assert audit["missing_values"]["customer_age"] == 195
    assert all(value == 0 for column, value in audit["missing_values"].items()
               if column not in {"restaurant_rating", "customer_age"})


def test_audit_does_not_modify_input():
    orders = read_orders(ROOT / "data/raw/orders.csv")
    before = orders.copy(deep=True)
    audit_orders(orders)
    pd.testing.assert_frame_equal(orders, before)


def test_clean_orders_shape_missing_values_and_ids():
    cleaned = clean_orders(read_orders(ROOT / "data/raw/orders.csv"))
    assert cleaned.shape == (4000, 22)
    assert cleaned.isna().sum().sum() == 0
    assert cleaned["order_id"].is_unique


def test_clean_orders_dates_and_outlier_flags():
    orders = read_orders(ROOT / "data/raw/orders.csv")
    unique = orders.drop_duplicates(keep="first")
    cleaned = clean_orders(orders)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])
    pd.testing.assert_series_equal(
        cleaned["order_date"], pd.to_datetime(unique["order_date"], format="%d-%m-%Y")
    )
    assert cleaned["is_high_value_order"].dtype == bool
    q1, q3 = unique["order_value_inr"].quantile([0.25, 0.75])
    expected = ((unique["order_value_inr"] < q1 - 1.5 * (q3 - q1))
                | (unique["order_value_inr"] > q3 + 1.5 * (q3 - q1)))
    pd.testing.assert_series_equal(cleaned["is_high_value_order"],
                                   expected.rename("is_high_value_order"))


def test_clean_orders_preserves_genuine_orders_and_input():
    orders = read_orders(ROOT / "data/raw/orders.csv")
    before = orders.copy(deep=True)
    unique = orders.drop_duplicates(keep="first")
    cleaned = clean_orders(orders)
    pd.testing.assert_frame_equal(orders, before)
    unchanged = orders.columns.difference(["order_date", "restaurant_rating", "customer_age"])
    pd.testing.assert_frame_equal(cleaned[unchanged], unique[unchanged])
    for column in ["restaurant_rating", "customer_age"]:
        observed = unique[column].notna()
        pd.testing.assert_series_equal(cleaned.loc[observed, column],
                                       unique.loc[observed, column])
        assert (cleaned.loc[~observed, column] == unique[column].median()).all()


def test_clean_orders_imputes_medians_after_deduplication():
    orders = pd.DataFrame({
        "order_id": ["A", "B", "C", "D"],
        "order_date": ["02-03-2025"] * 4,
        "restaurant_rating": [1.0, 3.0, 5.0, None],
        "customer_age": [20.0, 40.0, 60.0, None],
        "order_value_inr": [100, 200, 300, 400],
    })
    orders = pd.concat([orders, orders.iloc[[2, 2, 3]]], ignore_index=True)
    cleaned = clean_orders(orders)
    assert cleaned["order_id"].tolist() == ["A", "B", "C", "D"]
    assert cleaned.loc[3, "restaurant_rating"] == 3.0
    assert cleaned.loc[3, "customer_age"] == 40.0
    assert (cleaned["order_date"] == pd.Timestamp("2025-03-02")).all()


def test_clean_orders_flags_both_tails_but_not_fence_values():
    orders = pd.DataFrame({
        "order_value_inr": [39, 40, 90, 100, 110, 115, 120, 125, 130, 140, 150, 200, 201],
        "order_date": "01-12-2025",
        "restaurant_rating": 4.0,
        "customer_age": 30.0,
    })
    orders = pd.concat([orders, orders.iloc[[-1] * 8]], ignore_index=True)
    cleaned = clean_orders(orders)
    assert cleaned["is_high_value_order"].tolist() == [True] + [False] * 11 + [True]
    pd.testing.assert_series_equal(cleaned["order_value_inr"],
                                   orders["order_value_inr"].iloc[:13])


def test_clean_command_saves_csv_and_preserves_report_on_reruns(tmp_path, monkeypatch):
    raw_path = tmp_path / "data/raw/orders.csv"
    raw_path.parent.mkdir(parents=True)
    orders = read_orders(ROOT / "data/raw/orders.csv")
    orders.to_csv(raw_path, index=False)
    report_path = tmp_path / "docs/data_audit.md"
    report_path.parent.mkdir()
    original_report = "# Data Audit\n\n## Initial Observations\n\nExisting audit findings.\n"
    report_path.write_text(original_report, encoding="utf-8")
    monkeypatch.setattr(data, "__file__", str(tmp_path / "src/data.py"))
    monkeypatch.setattr("sys.argv", ["src.data", "--clean"])

    data.main()
    output_path = tmp_path / "data/processed/orders_clean.csv"
    saved = pd.read_csv(output_path, parse_dates=["order_date"])
    pd.testing.assert_frame_equal(saved, clean_orders(orders).reset_index(drop=True))
    first_csv = output_path.read_bytes()
    first_report = report_path.read_text(encoding="utf-8")
    assert first_report.startswith(original_report)
    later_notes = "\n## Manual Review\n\nPreserve these later findings too.\n"
    report_path.write_text(first_report + later_notes, encoding="utf-8")

    data.main()
    assert output_path.read_bytes() == first_csv
    assert report_path.read_text(encoding="utf-8") == first_report + later_notes
    assert first_report.count("\n## Data Cleaning\n") == 1

    write_audit_report(ROOT / "data/raw/orders.csv", ROOT / "data/raw/tickets.csv", report_path)
    updated_report = report_path.read_text(encoding="utf-8")
    assert updated_report.endswith(first_report[first_report.index("\n## Data Cleaning\n"):] + later_notes)


@pytest.mark.parametrize("column", ["restaurant_rating", "customer_age"])
@pytest.mark.parametrize("value", [None, float("inf")])
def test_clean_orders_rejects_unavailable_medians(column, value):
    orders = read_orders(ROOT / "data/raw/orders.csv").iloc[:3].copy()
    orders[column] = value
    before = orders.copy(deep=True)
    with pytest.raises(ValueError, match=f"median for {column}"):
        clean_orders(orders)
    pd.testing.assert_frame_equal(orders, before)


def test_clean_orders_rejects_conflicting_ids_without_changing_input():
    orders = read_orders(ROOT / "data/raw/orders.csv").iloc[:2].copy()
    orders["order_id"] = "SAME_ORDER"
    orders = pd.concat([orders, orders.iloc[[0]]], ignore_index=True)
    before = orders.copy(deep=True)
    with pytest.raises(ValueError, match="Conflicting order_id"):
        clean_orders(orders)
    pd.testing.assert_frame_equal(orders, before)


def test_audit_preserves_features_when_cleaning_section_is_absent(tmp_path):
    report_path = tmp_path / "audit.md"
    notes = "## Reviewer Notes\n\nKeep this note.\n\n## Feature Engineering\n\nKeep this feature report.\n"
    report_path.write_text("# Data Audit\n\n" + notes, encoding="utf-8")
    write_audit_report(ROOT / "data/raw/orders.csv", ROOT / "data/raw/tickets.csv", report_path)
    first_report = report_path.read_text(encoding="utf-8")
    assert notes in first_report
    write_audit_report(ROOT / "data/raw/orders.csv", ROOT / "data/raw/tickets.csv", report_path)
    assert report_path.read_text(encoding="utf-8") == first_report


def test_report_writers_preserve_unrelated_notes_on_repeated_runs(tmp_path):
    report_path = tmp_path / "audit.md"
    notes = ["Reviewer preamble.", "Overview note.", "Before cleaning note.",
             "Cleaning note.", "Feature note.", "Final note."]
    report = (ROOT / "docs/data_audit.md").read_text(encoding="utf-8")
    report = report.replace("# Data Audit\n", "# Data Audit\n\nReviewer preamble.\n", 1)
    for heading, note in [
        ("## Column Data Types", "### Reviewer Overview\n\nOverview note."),
        ("## Data Cleaning", "## Review Before Cleaning\n\nBefore cleaning note."),
        ("### Median Imputation", "### Reviewer Cleaning\n\nCleaning note."),
        ("### Feature Definitions", "### Reviewer Features\n\nFeature note."),
    ]:
        report = report.replace(heading + "\n", note + "\n\n" + heading + "\n", 1)
    report += "\n## Final Review\n\nFinal note.\n"
    report_path.write_text(report, encoding="utf-8")
    orders = read_orders(ROOT / "data/raw/orders.csv")
    cleaned = clean_orders(orders)
    features = build_features(cleaned)
    for run in range(2):
        write_audit_report(ROOT / "data/raw/orders.csv", ROOT / "data/raw/tickets.csv", report_path)
        data.write_cleaning_report(orders, cleaned, report_path)
        write_feature_report(cleaned, features, report_path)
        report = report_path.read_text(encoding="utf-8")
        assert all(report.count(note) == 1 for note in notes)
        headings = [line for line in report.splitlines() if line.startswith(("## ", "### "))]
        assert len(headings) == len(set(headings))
        assert report.index("Overview note.") < report.index("## Column Data Types")
        assert report.index("Cleaning note.") < report.index("### Median Imputation")
        assert report.index("Feature note.") < report.index("### Feature Definitions")
        if run == 0:
            first_report = report
        else:
            assert report == first_report
