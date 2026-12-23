"""Train and compare refund-risk models for Part B."""

from pathlib import Path
import json

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]


def prepare_modelling_data(
    path: str | Path = "data/processed/orders_model.csv",
) -> tuple[pd.DataFrame, pd.Series]:
    """Build one-hot segment features while excluding identifiers and target leakage."""
    frame = pd.read_csv(ROOT / path)
    frame = pd.get_dummies(frame, columns=["segment"], prefix="segment", dtype=int)

    excluded = {
        "order_id",
        "customer_id",
        "order_date",
        "distance_band",
        "membership_level",
        "city",
        "refund_requested",
    }
    feature_columns = [
        column
        for column in frame.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    X = frame[feature_columns].copy()
    y = frame["refund_requested"].astype(int)
    X = X.replace([float("inf"), float("-inf")], 0).fillna(0)
    return X, y


def train_refund_models() -> dict:
    X, y = prepare_modelling_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_accuracy = float(baseline.score(X_test, y_test))

    logistic = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])
    logistic.fit(X_train, y_train)

    random_forest = RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    random_forest.fit(X_train, y_train)

    xgboost = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgboost.fit(X_train, y_train)

    models = {
        "Logistic regression": logistic,
        "Random forest": random_forest,
        "XGBoost": xgboost,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        test_probability = model.predict_proba(X_test)[:, 1]
        test_prediction = (test_probability >= 0.5).astype(int)
        training_probability = model.predict_proba(X_train)[:, 1]
        training_roc_auc = roc_auc_score(y_train, training_probability)
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        )
        results[name] = {
            "test_precision": float(precision_score(y_test, test_prediction, zero_division=0)),
            "test_recall": float(recall_score(y_test, test_prediction, zero_division=0)),
            "test_f1": float(f1_score(y_test, test_prediction, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, test_probability)),
            "training_roc_auc": float(training_roc_auc),
            "cv_roc_auc_mean": float(cv_scores.mean()),
            "cv_roc_auc_std": float(cv_scores.std()),
            "gap": float(training_roc_auc - cv_scores.mean()),
        }

    logistic_probability = logistic.predict_proba(X_test)[:, 1]
    logistic_prediction = (logistic_probability >= 0.5).astype(int)
    logistic_cm = confusion_matrix(y_test, logistic_prediction)

    report_path = ROOT / "docs" / "modelling_report.md"
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    if "## Refund-Risk Split" in existing:
        existing = existing.split("## Refund-Risk Split", 1)[0].rstrip()
    train_counts = y_train.value_counts().sort_index().to_dict()
    test_counts = y_test.value_counts().sort_index().to_dict()
    train_refunds = int(train_counts.get(1, 0))
    train_no_refunds = int(train_counts.get(0, 0))
    test_refunds = int(test_counts.get(1, 0))
    test_no_refunds = int(test_counts.get(0, 0))

    comparison_rows = []
    overfitting_sentences = []
    for name, metrics in results.items():
        comparison_rows.append(
            f"| {name} | {metrics['test_precision']:.6f} | "
            f"{metrics['test_recall']:.6f} | {metrics['test_f1']:.6f} | "
            f"{metrics['test_roc_auc']:.6f} | "
            f"{metrics['cv_roc_auc_mean']:.6f} | "
            f"{metrics['cv_roc_auc_std']:.6f} | "
            f"{metrics['training_roc_auc']:.6f} |"
        )
        if metrics["gap"] >= 0.05:
            assessment = (
                f"Yes; overfitting is suggested by a "
                f"{metrics['gap']:.6f} training-minus-CV ROC AUC gap "
                f"({metrics['training_roc_auc']:.6f} - "
                f"{metrics['cv_roc_auc_mean']:.6f})."
            )
        else:
            assessment = (
                f"No clear overfitting; the training-minus-CV ROC AUC gap is "
                f"{metrics['gap']:.6f} "
                f"({metrics['training_roc_auc']:.6f} - "
                f"{metrics['cv_roc_auc_mean']:.6f})."
            )
        overfitting_sentences.append(f"- **{name}:** {assessment}")

    logistic_metrics = results["Logistic regression"]
    report_extension = f"""

## Refund-Risk Split

The order table was split with `random_state=42`, an 80 percent training part,
a 20 percent test part, and stratification on `refund_requested`.

| Partition | No refund (0) | Refund (1) | Total |
| --- | ---: | ---: | ---: |
| Train | {train_no_refunds} | {train_refunds} | {len(y_train)} |
| Test | {test_no_refunds} | {test_refunds} | {len(y_test)} |

The `segment` column was one-hot encoded before modelling. The reported
refund rate is preserved in both partitions by stratification.

## Majority Baseline

The `no refund` baseline accuracy on the test set is `{baseline_accuracy:.6f}`.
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
| Actual no refund | {int(logistic_cm[0, 0])} | {int(logistic_cm[0, 1])} |
| Actual refund | {int(logistic_cm[1, 0])} | {int(logistic_cm[1, 1])} |

- Precision: `{logistic_metrics["test_precision"]:.6f}`
- Recall: `{logistic_metrics["test_recall"]:.6f}`
- F1: `{logistic_metrics["test_f1"]:.6f}`
- ROC AUC: `{logistic_metrics["test_roc_auc"]:.6f}`

## Model Comparison

Five-fold stratified cross-validation used `shuffle=True` and `random_state=42` on the
training partition only. The training ROC AUC is measured on the training partition,
not on the test set.

| Model | Test precision | Test recall | Test F1 | Test ROC AUC | 5-fold CV ROC AUC mean | 5-fold CV ROC AUC std | Training ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(comparison_rows)}

### Overfitting Assessment

{chr(10).join(overfitting_sentences)}

Random forest OOB ROC is not used as the cross-validation result. Its OOB score is
`{random_forest.oob_score:.6f}`.
"""
    report_path.write_text(existing.rstrip() + report_extension, encoding="utf-8")

    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "random_state": 42,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "majority_baseline_accuracy": baseline_accuracy,
        "logistic_confusion_matrix": logistic_cm.tolist(),
        "models": results,
        "random_forest_oob_score": float(random_forest.oob_score),
    }
    (ROOT / "models" / "refund_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics_payload, indent=2))
    return models, results


if __name__ == "__main__":
    train_refund_models()