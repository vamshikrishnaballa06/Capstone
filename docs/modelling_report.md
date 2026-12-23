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

## Refund-Risk Split

The order table was split with `random_state=42`, an 80 percent training part,
a 20 percent test part, and stratification on `refund_requested`.

| Partition | No refund (0) | Refund (1) | Total |
| --- | ---: | ---: | ---: |
| Train | 2858 | 342 | 3200 |
| Test | 715 | 85 | 800 |

The `segment` column was one-hot encoded before modelling. The reported
refund rate is preserved in both partitions by stratification.

## Majority Baseline

The `no refund` baseline accuracy on the test set is `0.893750`.
Accuracy is a poor measure here because it rewards correct predictions of the dominant
majority class and can look strong even when the model finds almost no refund requests.
It also gives no view of refund recall or false-negative risk, which are more important
for a care operation.

## Logistic Regression

The standard scaler was fitted on the training partition only and applied to logistic
regression. Missing and infinite values were filled with zero after feature preparation.

### Logistic Regression Test Confusion Matrix

|  | Predicted no refund | Predicted refund |
| --- | ---: | ---: |
| Actual no refund | 537 | 178 |
| Actual refund | 29 | 56 |

- Precision: `0.239316`
- Recall: `0.658824`
- F1: `0.351097`
- ROC AUC: `0.793566`

## Model Comparison

Five-fold stratified cross-validation used `shuffle=True` and `random_state=42` on the
training partition only. The training ROC AUC is measured on the training partition,
not on the test set.

| Model | Test precision | Test recall | Test F1 | Test ROC AUC | 5-fold CV ROC AUC mean | 5-fold CV ROC AUC std | Training ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.239316 | 0.658824 | 0.351097 | 0.793566 | 0.763505 | 0.021252 | 0.789208 |
| Random forest | 1.000000 | 0.200000 | 0.333333 | 0.754035 | 0.744553 | 0.022972 | 1.000000 |
| XGBoost | 0.863636 | 0.223529 | 0.355140 | 0.731814 | 0.733066 | 0.010313 | 0.999528 |

### Overfitting Assessment

- **Logistic regression:** No clear overfitting; the training-minus-CV ROC AUC gap is 0.025703 (0.789208 - 0.763505).
- **Random forest:** Yes; overfitting is suggested by a 0.255447 training-minus-CV ROC AUC gap (1.000000 - 0.744553).
- **XGBoost:** Yes; overfitting is suggested by a 0.266462 training-minus-CV ROC AUC gap (0.999528 - 0.733066).

Random forest OOB ROC is not used as the cross-validation result. Its OOB score is
`1.000000`.
