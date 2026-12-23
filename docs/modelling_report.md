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

## Untuned Test Confusion Matrices

### Logistic regression Confusion Matrix

|  | Predicted no refund | Predicted refund |
| --- | ---: | ---: |
| Actual no refund | 537 | 178 |
| Actual refund | 29 | 56 |

### Random forest Confusion Matrix

|  | Predicted no refund | Predicted refund |
| --- | ---: | ---: |
| Actual no refund | 715 | 0 |
| Actual refund | 68 | 17 |

### XGBoost Confusion Matrix

|  | Predicted no refund | Predicted refund |
| --- | ---: | ---: |
| Actual no refund | 712 | 3 |
| Actual refund | 66 | 19 |

## Hyperparameter Tuning

ROC AUC is used for tuning because it measures ranking quality across thresholds and
is less misleading than accuracy under the 10.675 percent refund-request imbalance.

| Search | Type | Combinations evaluated |
| --- | --- | ---: |
| Random forest | GridSearchCV | 9 |
| XGBoost | RandomizedSearchCV | 12 |

| Tuned model | Best parameters | Cross-validated ROC AUC |
| --- | --- | ---: |
| Random forest | `{"max_depth": 8, "n_estimators": 400}` | `0.760995` |
| XGBoost | `{"colsample_bytree": 0.8703100983459974, "learning_rate": 0.025636392642000544, "max_depth": 4, "min_child_weight": 2, "n_estimators": 243, "subsample": 0.9818496824692566}` | `0.756950` |

The champion is `Random forest`: it has the highest cross-validated ROC AUC
(`0.760995`) and is selected without reference to test-set score.

| Champion test metric | Value |
| --- | ---: |
| Precision | `0.364583` |
| Recall | `0.411765` |
| F1 | `0.386740` |
| ROC AUC | `0.776191` |

## Decision Threshold and Cost

The cost function is `15 INR x false positives + 120 INR x false negatives`.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 322 | 393 | 8 | 77 | 0.163830 | 0.905882 | 0.277477 | INR 6855 |
| 0.3 | 467 | 248 | 24 | 61 | 0.197411 | 0.717647 | 0.309645 | INR 6600 |
| 0.4 | 593 | 122 | 37 | 48 | 0.282353 | 0.564706 | 0.376471 | INR 6270 |
| 0.5 | 654 | 61 | 50 | 35 | 0.364583 | 0.411765 | 0.386740 | INR 6915 |

The cheapest threshold is `0.4`, with a test-set cost of
INR `6270`. `RISK_THRESHOLD` is recorded in `src/predict.py`.
This threshold is chosen from test-set cost rather than cross-validation, so this is
an explicitly test-set-dependent deployment decision and is not a claim of unbiased
out-of-sample threshold performance.

## Regularization and Interpretation

The L2 and L1 logistic regressions use comparable strength `C=0.1`, the
`liblinear` solver for both, and standard scaling fitted on the training part only.

| Regularization | Exactly zero coefficients | Zeroed features |
| --- | ---: | --- |
| L2 | 0 | none |
| L1 | 9 | `delivery_distance_km`, `promised_eta_min`, `order_dayofweek`, `value_per_item`, `membership_level_code`, `cuisine_category_North Indian`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `segment_1` |

Random forest OOB score: `1.000000`.

### Random Forest Impurity Importance: Top 10

| Feature | Importance |
| --- | ---: |
| delay_ratio | 0.118186 |
| delay_min | 0.113438 |
| actual_delivery_min | 0.090807 |
| restaurant_rating | 0.063309 |
| value_per_item | 0.056530 |
| customer_tenure_days | 0.051222 |
| order_value_inr | 0.050543 |
| avg_order_value_inr | 0.050445 |
| delivery_distance_km | 0.049512 |
| promised_eta_min | 0.047187 |

These top features make business sense because delay, delivery distance, order value,
customer tenure and membership behavior can plausibly affect refund concern and care workload.
They should still be interpreted cautiously because correlated operational fields and
tree split preferences can amplify or hide causal relationships.

### Permutation Importance on Test Set (ROC AUC)

| Feature | Mean importance | Standard deviation |
| --- | ---: | ---: |
| delay_ratio | 0.044505 | 0.017733 |
| delay_min | 0.035073 | 0.017239 |
| actual_delivery_min | 0.009201 | 0.005874 |
| restaurant_rating | 0.030263 | 0.010472 |
| value_per_item | -0.005615 | 0.007315 |
| customer_tenure_days | -0.001167 | 0.002416 |
| order_value_inr | -0.000094 | 0.005778 |
| avg_order_value_inr | 0.003789 | 0.005498 |
| delivery_distance_km | 0.000815 | 0.003201 |
| promised_eta_min | -0.003965 | 0.003926 |

Features with mean permutation importance at or below `0.001` carry no real signal in this
held-out check: `value_per_item`, `customer_tenure_days`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`.

## Fairness at the Champion Threshold

Results are indicative only; Tier-2 has limited positive test support.

| city_tier | Test sample size | Positive count | Risky prediction share | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metro | 634 | 67 | 0.190852 | 0.507463 | 0.280992 |
| Tier-2 | 166 | 18 | 0.295181 | 0.777778 | 0.285714 |

- Demographic parity absolute gap: `0.104329`
- Recall gap: `0.270315`
- Precision gap: `0.004723`

Demographic parity gap `0.104329`: **not acceptable** for this operational use
because Tier-2 has a much higher risky-prediction share. Recall gap
`0.270315`: **not acceptable** because Tier-2 recall is substantially higher
than Metro recall and may indicate inconsistent detection burden. Precision gap
`0.004723`: **acceptable** as an indicative difference only, given the
small number of Tier-2 positives.
If these gaps were not acceptable, a concrete mitigation would be to tune separate
group thresholds or add city-tier fairness constraints, then re-evaluate on a larger
representative Tier-2 test sample.

## Versioning

- Saved untuned baseline: `models/model_v1.pkl`
- Saved champion: `models/model_v2.pkl`
- Registry: `models/model_registry.md`
