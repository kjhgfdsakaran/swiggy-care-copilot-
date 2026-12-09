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

Only missing values are filled; existing ratings and ages are retained.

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
