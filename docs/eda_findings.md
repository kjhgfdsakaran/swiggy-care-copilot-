# Exploratory Data Analysis

I ran all EDA checks directly on `data/raw/orders.csv` (all 4,080 rows including the 80 exact duplicates) before any cleaning or imputation. Pandas drops nulls per metric (`skipna=True`), and I left outliers in place rather than trimming them.

## Five-number Summary

|                      |   Minimum |     Q1 |   Median |    Q3 |   Maximum |
|:---------------------|----------:|-------:|---------:|------:|----------:|
| order_value_inr      |      95   | 244.75 |    312   | 430   |      8874 |
| delivery_distance_km |       0.4 |   2.4  |      3.7 |   5.4 |        14 |
| actual_delivery_min  |      13   |  39    |     49   |  59   |       290 |
| restaurant_rating    |       2.5 |   3.7  |      4.1 |   4.4 |         5 |

## Skewness

|                      |   Skewness |
|:---------------------|-----------:|
| order_value_inr      |  12.342    |
| actual_delivery_min  |   2.62939  |
| delivery_distance_km |   1.05935  |
| restaurant_rating    |  -0.138545 |

`order_value_inr` is by far the most skewed feature (`12.342`): half the orders sit at or below 312 INR while the upper tail stretches to 8,874 INR.

## Outlier Analysis

|                      |     Q1 |    Q3 |    IQR |   Lower fence |   Upper fence |   Outlier count |
|:---------------------|-------:|------:|-------:|--------------:|--------------:|----------------:|
| order_value_inr      | 244.75 | 430   | 185.25 |       -33.125 |       707.875 |             421 |
| delivery_distance_km |   2.4  |   5.4 |   3    |        -2.1   |         9.9   |             106 |
| actual_delivery_min  |  39    |  59   |  20    |         9     |        89     |             108 |
| restaurant_rating    |   3.7  |   4.4 |   0.7  |         2.65  |         5.45  |              13 |

## Correlation Analysis

Pearson correlations with `refund_requested`, ordered by `|r|`:

|                      |   Pearson correlation |
|:---------------------|----------------------:|
| actual_delivery_min  |            0.334324   |
| restaurant_rating    |           -0.120365   |
| order_hour           |            0.0769163  |
| items_count          |            0.0511569  |
| orders_last_90d      |           -0.03367    |
| avg_order_value_inr  |            0.0333707  |
| delivery_distance_km |            0.0197072  |
| promised_eta_min     |            0.0170142  |
| customer_tenure_days |           -0.0153894  |
| customer_age         |           -0.00618309 |
| order_value_inr      |            0.00040502 |

## Refund Rates

Refund percentage is `mean(refund_requested) * 100` within each slice.

### city_tier

| city_tier   |   orders |   refunds |   refund_percentage |
|:------------|---------:|----------:|--------------------:|
| Metro       |     3242 |       326 |             10.0555 |
| Tier-2      |      838 |       110 |             13.1265 |

### payment_mode

| payment_mode     |   orders |   refunds |   refund_percentage |
|:-----------------|---------:|----------:|--------------------:|
| Card             |      758 |        83 |             10.9499 |
| Cash on Delivery |      696 |        84 |             12.069  |
| UPI              |     2208 |       221 |             10.0091 |
| Wallet           |      418 |        48 |             11.4833 |

### weather

| weather   |   orders |   refunds |   refund_percentage |
|:----------|---------:|----------:|--------------------:|
| Clear     |     3299 |       323 |             9.79085 |
| Rain      |      781 |       113 |            14.4686  |

## Key Findings

- `order_value_inr` has the largest skew (`12.342`), driven by high-value baskets rather than data corruption.
- Across the four numeric checks, 648 flags hit 604 distinct raw rows (some rows are flagged on multiple columns).
- `actual_delivery_min` shows the strongest linear link to `refund_requested` (`r = 0.334`), followed by `restaurant_rating` (`r = -0.120`), while Rain orders (`14.47%`) and Tier-2 orders (`13.13%`) request refunds more often than Clear (`9.79%`) and Metro (`10.06%`) orders.
