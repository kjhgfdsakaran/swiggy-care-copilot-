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

All records are synthetic. Every count matches the assignment reference numbers.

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

Summary statistics below come from raw `orders.csv` before deduplication.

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

|                               |   Rows |   Refund |   Non-refund | Refund percentage   |
|:------------------------------|-------:|---------:|-------------:|:--------------------|
| Raw rows                      |   4080 |      436 |         3644 | 10.686%             |
| After exact-row deduplication |   4000 |      427 |         3573 | 10.675%             |

## Initial Observations

- Only `restaurant_rating` (169 missing) and `customer_age` (195 missing) have nulls.
- Dropping exact duplicates removes 80 rows and leaves 4,000 unique orders across 1,048 customers.
- The deduplicated refund rate is 10.675% (427 of 4,000).

## Versions Used

- Python: 3.14.7
- NumPy: 2.5.5
- pandas: 3.1.2

Reproduce this section with `python -m src.data --audit`.

## Data Cleaning

Part A, Task 5 (`src/data.py`). `clean_orders()` copies the input DataFrame before touching anything.

| Measure | Result |
|---|---:|
| Shape before cleaning (rows, columns) | (4080, 21) |
| Shape after cleaning (rows, columns) | (4000, 22) |
| Exact duplicates removed | 80 |
| Unique order IDs after cleaning | 4000 |
| Order IDs are unique | True |

I run `drop_duplicates(keep="first")` first so repeated rows do not skew medians or IQR quantiles, then parse `order_date` strictly with `format="%d-%m-%Y"`. If two rows share an `order_id` with conflicting values, cleaning raises `ValueError` instead of silently picking one.

### Median Imputation

| Column | Median used | Why median |
|---|---:|---|
| restaurant_rating | 4.1 | Resists extreme low or high ratings better than the mean. |
| customer_age | 41.0 | Stays centered when age skews toward older or younger buckets. |

Non-missing values are left untouched, and `clean_orders()` raises `ValueError` if either median is non-finite.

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

Missing counts drop from 364 raw (354 after deduplication) to 0. `is_high_value_order` also has 0 nulls.

### Order Value Outliers

| Measure | Value |
|---|---:|
| Q1 | 245.0 |
| Q3 | 429.0 |
| IQR = Q3 - Q1 | 184.0 |
| Lower fence = Q1 - 1.5 * IQR | -31.0 |
| Upper fence = Q3 + 1.5 * IQR | 705.0 |
| Flagged orders | 410 |

`is_high_value_order` checks strict inequality (`< -31.0` or `> 705.0`); values on the fence stay `False`. I kept all 410 flagged orders and their original rupee amounts because large group orders are legitimate traffic rather than corrupt records.

Computing medians and IQR fences across all 4,000 deduplicated rows is an assignment simplification. In a strict production setup, I would fit both inside the training split and apply them unchanged to validation and test rows.

Reproduce with `python -m src.data --clean`, which writes `data/processed/orders_clean.csv` (without index).

## Feature Engineering

Part A, Task 6 (`src/features.py`). `build_features(df)` copies the cleaned orders and keeps `order_id`, `customer_id`, and `refund_requested` (when present), so the exact same code handles both batch training tables and single-row inference dicts without the target column.

Missing or unknown categories, non-finite numeric fields, and `promised_eta_min <= 0` or `items_count <= 0` raise `ValueError`. Negative `delay_min` values (early deliveries) are valid and kept as-is.

| Measure | Result |
|---|---:|
| Input shape (rows, columns) | (4000, 22) |
| Final dataset shape (rows, columns) | (4000, 44) |
| New feature columns | 22 |
| Missing values after feature engineering | 0 |

### Feature Definitions

`order_date` is parsed to datetime if passed as ISO date strings.

| Feature | Definition |
|---|---|
| order_month | Calendar month (`1` to `12`). |
| order_dayofweek | Day of week (`0` = Monday to `6` = Sunday). |
| is_weekend | `True` on Saturday (`5`) or Sunday (`6`). |
| delay_min | `actual_delivery_min - promised_eta_min` (negative for early deliveries). |
| delay_ratio | `delay_min / promised_eta_min`. |
| value_per_item | `order_value_inr / items_count`. |
| distance_band | `pd.cut()` over `(-inf, 3, 6, inf]` labeled `Short`, `Medium`, `Long`. |
| membership_level_code | Explicit mapping: `Basic = 0`, `Silver = 1`, `Gold = 2`. |

I mapped `membership_level` manually instead of using alphabetical label encoding, which would put `Gold` (`1`) below `Silver` (`2`).

### One-Hot Encoding

`pd.get_dummies(..., dtype=int)` encodes four nominal columns using the fixed category lists in `ONE_HOT_CATEGORIES` so a single-row prediction produces the exact same 14 columns in the same order as the full 4,000-row table.

| Original column | New encoded feature columns |
|---|---|
| city_tier | `city_tier_Metro`, `city_tier_Tier-2` |
| cuisine_category | `cuisine_category_North Indian`, `cuisine_category_South Indian`, `cuisine_category_Biryani`, `cuisine_category_Fast Food`, `cuisine_category_Desserts`, `cuisine_category_Chinese` |
| payment_mode | `payment_mode_UPI`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet` |
| weather | `weather_Clear`, `weather_Rain` |

### Scaling and Assignment Simplifications

`build_features()` does not scale numeric columns; scaling belongs inside the training pipeline (`StandardScaler` fitted on training rows only in `src/train.py`). Whole-dataset cleaning and whole-customer segmentation remain known assignment simplifications.

Reproduce with `python -m src.features` (`data/processed/orders_features.csv`).

## Part A Verification

Verified on 2026-12-09 in `.venv` (Python 3.14.7, NumPy 2.5.5, pandas 3.1.2, tabulate 0.10.0, pytest 9.2.0):

| Reference check | Actual result | Match |
|---|---|---|
| Raw orders: 4,080 rows, 21 columns | (4080, 21) | Yes |
| Exact duplicate rows: 80 | 80 | Yes |
| Unique orders: 4,000 | 4,000 | Yes |
| Unique customers: 1,048 | 1,048 | Yes |
| Missing raw ratings / ages: 169 / 195 | 169 / 195 | Yes |
| Deduplicated refunds / rate: 427 / 10.675% | 427 / 10.675% | Yes |
| Tickets: 900, six categories | 900 (150 each) | Yes |
| Policy sections: 12 | 12 | Yes |
| Cleaned shape: 4,000 rows, 22 columns | (4000, 22), 0 nulls | Yes |
| Feature shape: 4,000 rows, 44 columns | (4000, 44), 0 nulls | Yes |

One expected difference to keep straight: EDA runs on all 4,080 raw rows and finds 421 order-value outliers, whereas cleaning runs after removing the 80 exact duplicates and flags 410. Running `src/generate_data.py` inside a temporary directory reproduced `orders.csv`, `tickets.csv`, and `policies.md` byte for byte against the checked-in `data/raw/` files.
