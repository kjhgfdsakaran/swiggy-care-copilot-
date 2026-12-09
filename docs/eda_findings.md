# Exploratory Data Analysis

This analysis uses raw orders before cleaning, including duplicate rows. Pandas excludes missing values from the applicable summaries, skew, correlations, and group calculations. Outliers are reported but not removed.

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

The column with the largest absolute skewness is order_value_inr, because its absolute skewness (12.342) is greater than that of the other three columns.

For order_value_inr, the median is 312, while values range from 95 to 8874. The much longer upper tail explains the large positive skewness.

## Outlier Analysis

|                      |     Q1 |    Q3 |    IQR |   Lower fence |   Upper fence |   Outlier count |
|:---------------------|-------:|------:|-------:|--------------:|--------------:|----------------:|
| order_value_inr      | 244.75 | 430   | 185.25 |       -33.125 |       707.875 |             421 |
| delivery_distance_km |   2.4  |   5.4 |   3    |        -2.1   |         9.9   |             106 |
| actual_delivery_min  |  39    |  59   |  20    |         9     |        89     |             108 |
| restaurant_rating    |   3.7  |   4.4 |   0.7  |         2.65  |         5.45  |              13 |

## Correlation Analysis

Pearson correlations with refund_requested, sorted by absolute magnitude:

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

Refund percentage is the group mean of the binary refund_requested column multiplied by 100.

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

- order_value_inr has the largest absolute skewness (12.342) among the four measures.
- 648 outlier flags across 604 distinct raw rows fall outside the IQR fences across the four measures; none were removed. A row can be flagged in more than one column.
- The strongest numeric association with refund_requested by absolute Pearson correlation is actual_delivery_min (0.334).
