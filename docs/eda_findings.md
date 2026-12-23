# Part A - Exploratory Data Analysis Findings

## a. Five-Number Summaries

| Column | Minimum | Q1 | Median | Q3 | Maximum |
| --- | --- | --- | --- | --- | --- |
| order_value_inr | 95 | 244.75 | 312.0 | 430.0 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 |
| actual_delivery_min | 13 | 39.0 | 49.0 | 59.0 | 290 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5.0 |

The most skewed column is `order_value_inr` with skewness `12.342`. Its tail is visibly longer than the other four selected distributions, so the median is a better representative than the mean for a central tendency summary.

## b. 1.5 x IQR Outliers

the lower fence Q1 - 1.5*IQR and
the upper fence Q3 + 1.5*IQR

| Column | Lower fence | Upper fence | Outlier count |
| --- | --- | --- | --- |
| order_value_inr | -33.125 | 707.875 | 421 |
| delivery_distance_km | -2.100000000000001 | 9.900000000000002 | 106 |
| actual_delivery_min | 9.0 | 89.0 | 108 |
| restaurant_rating | 2.65 | 5.450000000000001 | 13 |

## c. Numeric Correlations with refund_requested

Columns are sorted by absolute correlation.

| Column | Correlation | Absolute correlation |
| --- | --- | --- |
| actual_delivery_min | 0.334324 | 0.334324 |
| restaurant_rating | -0.120365 | 0.120365 |
| order_hour | 0.076916 | 0.076916 |
| items_count | 0.051157 | 0.051157 |
| orders_last_90d | -0.033670 | 0.033670 |
| avg_order_value_inr | 0.033371 | 0.033371 |
| delivery_distance_km | 0.019707 | 0.019707 |
| promised_eta_min | 0.017014 | 0.017014 |
| customer_tenure_days | -0.015389 | 0.015389 |
| customer_age | -0.006183 | 0.006183 |
| order_value_inr | 0.000405 | 0.000405 |

## d. Refund Requested Rates

Percent values are percentage of raw orders with `refund_requested = 1`; exact duplicate rows remain present for this raw EDA.

| Grouping column | Category | Refund rate |
| --- | --- | --- |
| city_tier | Metro | 10.06% |
| city_tier | Tier-2 | 13.13% |
| payment_mode | Card | 10.95% |
| payment_mode | Cash on Delivery | 12.07% |
| payment_mode | UPI | 10.01% |
| payment_mode | Wallet | 11.48% |
| weather | Clear | 9.79% |
| weather | Rain | 14.47% |
