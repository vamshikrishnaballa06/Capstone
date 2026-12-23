# Part A - Data Audit

## Environment

- Python: 3.11.5
- NumPy: 2.2.1
- pandas: 2.2.3
- Dataset seed: `2604`
- Split seed for later modelling: `42`

## Raw Orders Audit

- Shape: `4080 rows x 21 columns`
- Fully duplicated rows: `80`
- Unique orders after exact duplicate removal: `4000`
- Clean orders written: `4000`
- Tickets shape: `900 rows x 4 columns`

### Raw Per-Column Data Types

| Column | Data type |
| --- | --- |
| order_id | object |
| customer_id | object |
| order_date | object |
| order_hour | int64 |
| city | object |
| city_tier | object |
| cuisine_category | object |
| membership_level | object |
| payment_mode | object |
| weather | object |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Raw Missing Values

| Column | Missing count |
| --- | --- |
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

### Numeric Summary

| Statistic | order_hour | items_count | order_value_inr | delivery_distance_km | promised_eta_min | actual_delivery_min | restaurant_rating | customer_age | customer_tenure_days | orders_last_90d | avg_order_value_inr | refund_requested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| count | 4080.000000 | 4080.000000 | 4080.000000 | 4080.000000 | 4080.000000 | 4080.000000 | 3911.000000 | 3885.000000 | 4080.000000 | 4080.000000 | 4080.000000 | 4080.000000 |
| mean | 17.283333 | 3.589216 | 397.343873 | 4.132034 | 36.512255 | 50.958333 | 4.084045 | 40.797683 | 557.573529 | 10.912990 | 370.720343 | 0.106863 |
| std | 3.780392 | 1.583620 | 370.399715 | 2.368741 | 9.917178 | 18.839660 | 0.491884 | 13.888690 | 293.421539 | 5.775062 | 184.174252 | 0.308977 |
| min | 10.000000 | 1.000000 | 95.000000 | 0.400000 | 15.000000 | 13.000000 | 2.500000 | 18.000000 | 3.000000 | 1.000000 | 156.000000 | 0.000000 |
| 25% | 14.000000 | 2.000000 | 244.750000 | 2.400000 | 29.000000 | 39.000000 | 3.700000 | 28.000000 | 417.750000 | 5.000000 | 262.000000 | 0.000000 |
| 50% | 18.000000 | 3.000000 | 312.000000 | 3.700000 | 35.000000 | 49.000000 | 4.100000 | 41.000000 | 588.000000 | 13.000000 | 298.500000 | 0.000000 |
| 75% | 20.000000 | 5.000000 | 430.000000 | 5.400000 | 42.000000 | 59.000000 | 4.400000 | 53.000000 | 755.000000 | 15.000000 | 355.000000 | 0.000000 |
| max | 23.000000 | 9.000000 | 8874.000000 | 14.000000 | 80.000000 | 290.000000 | 5.000000 | 65.000000 | 1309.000000 | 22.000000 | 963.000000 | 1.000000 |

## Cleaning Choices

- `restaurant_rating` missing values were filled with the median `4.1` on the deduplicated clean table. The median is robust to skew and leaves the rating on its natural 2.5 to 5.0 scale.
- `customer_age` missing values were filled with the median `41.0`. The median is a stable representative value for an age distribution and avoids an extreme-value effect.
- `is_high_value_order` flags `410` of 4,000 rows using the order-value IQR rule. This is roughly 10 percent, intentionally broader than the eight injected extreme values. Deleting these rows would discard ordinary but statistically high basket values and weaken downstream refund-risk coverage.
- `distance_band` uses the edges `(-inf, 2.0, 5.0, 8.0, inf)` with labels `Very Short`, `Short`, `Medium`, and `Long`. Every row falls in exactly one band, including the minimum and maximum observed distances.
- `membership_level_code` uses the explicit ordinal mapping `Basic=0`, `Silver=1`, `Gold=2`. Alphabetical integer encoding would place Basic, Gold, and Silver in the wrong rank order and would imply a false numeric spacing.
- Feature scaling is deferred to Part B because scaling belongs inside the training pipeline. The audit and cleaning statistics are computed over all available rows here, so this is a known simplification and the held-out test set is not fully isolated from cleaning statistics. It is not used to tune model choices.
- High-cardinality `customer_id`, `order_id`, city names, and the target are not silently discarded. Nominal model inputs use one-hot encoding in `build_features`.

## Processed Artifacts

- `data/processed/orders_clean.csv`: `4000 rows`, `22 columns`, zero missing values, and unique `order_id`.
- `data/processed/orders_features.csv`: `4000 rows`, `40 columns`.
