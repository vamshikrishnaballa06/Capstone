# Model Registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | `LogisticRegression pipeline` | {"class_weight": "balanced", "max_iter": 1000} | `0.793566` | `0.351097` | 2026-12-23 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | `Random forest` | `{"max_depth": 8, "n_estimators": 400}` | `0.776191` | `0.386740` | 2026-12-23 |
