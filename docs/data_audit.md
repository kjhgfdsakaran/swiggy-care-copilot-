# Data Audit

## Dataset Overview

|                     |   Value |
|:--------------------|--------:|
| Orders rows         |    4080 |
| Orders columns      |      21 |
| Tickets rows        |     900 |
| Tickets columns     |       4 |
| Unique order IDs    |    4000 |
| Unique customer IDs |    1048 |

All datasets are synthetic. Assignment reference comparison: All checked values match.

## Column Data Types

|                      | Data type   |
|:---------------------|:------------|
| order_id             | str         |
| customer_id          | str         |
| order_date           | str         |
| order_hour           | int64       |
| city                 | str         |
| city_tier            | str         |
| cuisine_category     | str         |
| membership_level     | str         |
| payment_mode         | str         |
| weather              | str         |
| items_count          | int64       |
| order_value_inr      | int64       |
| delivery_distance_km | float64     |
| promised_eta_min     | int64       |
| actual_delivery_min  | int64       |
| restaurant_rating    | float64     |
| customer_age         | float64     |
| customer_tenure_days | int64       |
| orders_last_90d      | int64       |
| avg_order_value_inr  | int64       |
| refund_requested     | int64       |

## Missing Values

|                      |   Missing values |
|:---------------------|-----------------:|
| order_id             |                0 |
| customer_id          |                0 |
| order_date           |                0 |
| order_hour           |                0 |
| city                 |                0 |
| city_tier            |                0 |
| cuisine_category     |                0 |
| membership_level     |                0 |
| payment_mode         |                0 |
| weather              |                0 |
| items_count          |                0 |
| order_value_inr      |                0 |
| delivery_distance_km |                0 |
| promised_eta_min     |                0 |
| actual_delivery_min  |                0 |
| restaurant_rating    |              169 |
| customer_age         |              195 |
| customer_tenure_days |                0 |
| orders_last_90d      |                0 |
| avg_order_value_inr  |                0 |
| refund_requested     |                0 |

## Duplicate Records

| Measure | Count |
|---|---:|
| Raw exact duplicate rows | 80 |
| Rows after exact-row deduplication | 4000 |

## Descriptive Statistics

Statistics describe raw orders and include count, mean, standard deviation, minimum, quartiles, and maximum.

|                      |   count |       mean |        std |   min |     Q1 |   Median |    Q3 |   max |
|:---------------------|--------:|-----------:|-----------:|------:|-------:|---------:|------:|------:|
| order_hour           |    4080 |  17.2833   |   3.78039  |  10   |  14    |     18   |  20   |    23 |
| items_count          |    4080 |   3.58922  |   1.58362  |   1   |   2    |      3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344    | 370.4      |  95   | 244.75 |    312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.13203  |   2.36874  |   0.4 |   2.4  |      3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.5123   |   9.91718  |  15   |  29    |     35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.9583   |  18.8397   |  13   |  39    |     49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.08405  |   0.491884 |   2.5 |   3.7  |      4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.7977   |  13.8887   |  18   |  28    |     41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574    | 293.422    |   3   | 417.75 |    588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913    |   5.77506  |   1   |   5    |     13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72     | 184.174    | 156   | 262    |    298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.106863 |   0.308977 |   0   |   0    |      0   |   0   |     1 |

## Refund Distribution

The raw row includes duplicates; the second row is after exact-row deduplication.

|                               |   Rows |   Refund |   Non-refund | Refund percentage   |
|:------------------------------|-------:|---------:|-------------:|:--------------------|
| Raw rows                      |   4080 |      436 |         3644 | 10.686%             |
| After exact-row deduplication |   4000 |      427 |         3573 | 10.675%             |

## Initial Observations

- Missing values are present in restaurant_rating (169) and customer_age (195).
- Exact-row deduplication removes 80 rows.
- The deduplicated refund rate is 10.675%.

## Versions Used

- Python: 3.14.7
- NumPy: 2.5.5
- pandas: 3.1.2

Reproduce this report with `python -m src.data --audit`.

## Data Cleaning

Part A, Task 5. The input DataFrame is copied before cleaning.

| Measure | Result |
|---|---:|
| Shape before cleaning (rows, columns) | (4080, 21) |
| Shape after cleaning (rows, columns) | (4000, 22) |
| Exact duplicates removed | 80 |
| Unique order IDs after cleaning | 4000 |
| Order IDs are unique | True |

Exact duplicates are removed with `drop_duplicates(keep="first")` before calculating medians or IQR fences. `order_date` is converted to datetime with the explicit format `%d-%m-%Y`.

### Median Imputation

| Column | Median used | Reason for choosing median |
|---|---:|---|
| restaurant_rating | 4.1 | Represents a typical rating and is resistant to unusually low or high ratings. |
| customer_age | 41.0 | Represents a typical age and is resistant to extreme ages or a skewed age distribution. |

Only missing values are filled; existing ratings and ages are retained. Cleaning raises `ValueError` if a finite median cannot be calculated or conflicting order IDs remain after exact-row deduplication.

### Missing Values After Cleaning

|                      |   Before cleaning |   After deduplication |   After cleaning |
|:---------------------|------------------:|----------------------:|-----------------:|
| order_id             |                 0 |                     0 |                0 |
| customer_id          |                 0 |                     0 |                0 |
| order_date           |                 0 |                     0 |                0 |
| order_hour           |                 0 |                     0 |                0 |
| city                 |                 0 |                     0 |                0 |
| city_tier            |                 0 |                     0 |                0 |
| cuisine_category     |                 0 |                     0 |                0 |
| membership_level     |                 0 |                     0 |                0 |
| payment_mode         |                 0 |                     0 |                0 |
| weather              |                 0 |                     0 |                0 |
| items_count          |                 0 |                     0 |                0 |
| order_value_inr      |                 0 |                     0 |                0 |
| delivery_distance_km |                 0 |                     0 |                0 |
| promised_eta_min     |                 0 |                     0 |                0 |
| actual_delivery_min  |                 0 |                     0 |                0 |
| restaurant_rating    |               169 |                   165 |                0 |
| customer_age         |               195 |                   189 |                0 |
| customer_tenure_days |                 0 |                     0 |                0 |
| orders_last_90d      |                 0 |                     0 |                0 |
| avg_order_value_inr  |                 0 |                     0 |                0 |
| refund_requested     |                 0 |                     0 |                0 |

Total missing values: 364 before cleaning, 354 after deduplication, and 0 after cleaning. The new boolean column `is_high_value_order` has 0 missing values.

### Order Value Outliers

| Measure | Value |
|---|---:|
| Q1 | 245.0 |
| Q3 | 429.0 |
| IQR = Q3 - Q1 | 184.0 |
| Lower fence = Q1 - 1.5 * IQR | -31.0 |
| Upper fence = Q3 + 1.5 * IQR | 705.0 |
| Flagged orders | 410 |

`is_high_value_order` is True for values strictly below the lower fence or strictly above the upper fence, including either tail despite the column name. Values on the fences are False.

All outliers and their original order values are kept. Unusually large orders can represent large baskets or premium purchases; an IQR flag alone is not evidence of an error. Only exact duplicate rows are removed, preserving genuine orders for later analysis.

Calculating cleaning statistics on the entire deduplicated dataset is a known simplification of this assignment. For later predictive modeling, fit medians and IQR fences on the training data only and apply them unchanged to validation and test data to avoid data leakage.

Reproduce with `python -m src.data --clean`. The cleaned data is saved to `data/processed/orders_clean.csv` without an index; dates are stored as ISO date strings in CSV and remain datetime values in the returned DataFrame.

## Feature Engineering

Part A, Task 6. `build_features(df)` copies the cleaned orders and retains all original columns, including `order_id`, `customer_id`, and `refund_requested` when present. The target is optional, so the same function supports a single order for prediction.

Missing or unsupported categories, nonfinite numeric inputs or derived results, and nonpositive promised ETA or item counts raise `ValueError`. Negative delivery delays remain valid.

| Measure | Result |
|---|---:|
| Input shape (rows, columns) | (4000, 22) |
| Final dataset shape (rows, columns) | (4000, 44) |
| New feature columns | 22 |
| Missing values after feature engineering | 0 |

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
| city_tier | `city_tier_Metro`, `city_tier_Tier-2` |
| cuisine_category | `cuisine_category_North Indian`, `cuisine_category_South Indian`, `cuisine_category_Biryani`, `cuisine_category_Fast Food`, `cuisine_category_Desserts`, `cuisine_category_Chinese` |
| payment_mode | `payment_mode_UPI`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet` |
| weather | `weather_Clear`, `weather_Rain` |

### Scaling and Assignment Simplifications

No feature scaling is performed. For future modeling, fit scaling parameters only on training data and apply the fitted transformation unchanged to validation, test, and prediction data; fitting on the entire dataset would leak information about held-out data into training.

Whole-dataset cleaning statistics and the assignment's planned use of whole-dataset customer segmentation statistics are known simplifications. Customer segmentation is not implemented in this task; for a leakage-safe predictive evaluation, learned preprocessing and segmentation statistics should be fitted only on training data.

Reproduce with `python -m src.features`, which reads `data/processed/orders_clean.csv` and saves `data/processed/orders_features.csv` without a DataFrame index.

## Part A Verification

Verified on 2026-12-09 using the project virtual environment: Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, tabulate 0.10.0, and pytest 9.2.0. All imported third-party packages are pinned in `requirements.txt`; `pip check` found no broken requirements.

| Assignment reference | Actual result | Match |
|---|---|---|
| Raw orders: 4,080 rows, 21 columns | (4080, 21) | Yes |
| Exact duplicate rows: 80 | 80 | Yes |
| Unique orders: 4,000 | 4,000 | Yes |
| Unique customers: 1,048 | 1,048 | Yes |
| Missing raw ratings / ages: 169 / 195 | 169 / 195 | Yes |
| Deduplicated refunds / rate: 427 / 10.675% | 427 / 10.675% | Yes |
| Tickets: 900, six categories | 900, six categories with 150 each | Yes |
| Policy sections: 12 | 12 | Yes |
| Cleaned shape: 4,000 rows, 22 columns | (4000, 22), zero missing values | Yes |
| Feature shape: 4,000 rows, 44 columns | (4000, 44), zero missing values | Yes |

No differences from the supplied assignment reference values were found. The raw EDA order-value outlier count (421) and cleaned count (410) differ because cleaning removes exact duplicates before recalculating the IQR; all genuine orders and their original values remain. The EDA summary was corrected to distinguish 648 outlier flags from 604 distinct raw rows across the four analyzed columns; this was a reporting error, not a change to the data or per-column counts.

The original generator matches its first full committed version (`b48d778`) byte for byte. It was executed with the virtual-environment Python in a temporary directory; SHA-256 comparisons matched all three existing raw files, which were never overwritten during verification.

The audit's data types, missing counts, and statistics for all 12 numeric columns match recalculation. The EDA's four five-number summaries, skewness values, IQR counts, correlations sorted by absolute value, and grouped refund rates also match recalculation. Cleaning and feature generation preserve the input DataFrames, all genuine order IDs, and the target when present; single-row prediction without a target produces 43 columns with no missing values. No scaling or model training is performed.

The complete Part A pipeline was rerun twice with identical report and processed-file outputs and no duplicate or erased report sections. Following the approved validation and report-preservation fixes, the virtual-environment test suite passes 66 tests, including invalid-input checks, overlapping outlier flags, skewness direction, and preservation of unrelated report sections. Both processed CSVs remain byte-identical to the outputs before these fixes.

Repository review found the expected scaffold and Part A files, branch `main`, and no tracked virtual-environment/cache files or detected credential patterns. At the initial verification there were five descriptive commits; the requirement of at least 15 across Parts A to F remains outstanding for the final project. No commits or pushes were made during verification or the approved fixes, and Part B remains unimplemented.
