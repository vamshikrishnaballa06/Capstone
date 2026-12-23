# Part B - Customer Segmentation and Refund-Risk Modelling

## Customer Segmentation

The customer table contains one row per `customer_id`. The three clustering inputs
`orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` were standardized
with `StandardScaler` before fitting K-Means with `random_state=42` and `n_init=10`.

### K-Means Results

| K | Inertia | Silhouette score |
| ---: | ---: | ---: |
| 2 | 1473.633819 | 0.533694 |
| 3 | 465.906147 | 0.700049 |
| 4 | 362.447989 | 0.582470 |
| 5 | 305.233051 | 0.577652 |
| 6 | 260.350468 | 0.491857 |

Selected K: `3` because it has the highest silhouette score (`0.700049`)
and is at the clear inertia elbow: K=3 reduces inertia by `1007.73` from K=2.
Later decreases range from `44.88` to `103.46`.
The silhouette score measures separation and cohesion, while inertia measures within-cluster
compression, so K=3 balances distinct groups with diminishing additional gains.

### Segment Profiles

| Segment | Business name | Customers | Mean orders / 90d | Mean avg order value (INR) | Mean tenure (days) | Order refund rate |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | New Light | 366 | 2.22 | 325.95 | 60.99 | 11.41% |
| 1 | Loyal Established | 412 | 14.00 | 278.58 | 704.57 | 9.90% |
| 2 | High-Value Frequent | 270 | 5.12 | 740.00 | 510.99 | 12.78% |

## Saved Segmentation Artifacts

- `data/processed/orders_model.csv`
- `data/processed/customer_segments.csv`
- `data/processed/segment_profiles.csv`
- `models/segmenter.pkl`
