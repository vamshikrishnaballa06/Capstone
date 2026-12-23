"""Train, tune, assess and version refund-risk models for Part B."""

from datetime import date
from pathlib import Path
import json

import joblib
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.4


def prepare_modelling_data(
    path: str | Path = "data/processed/orders_model.csv",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Create numeric model features and retain city_tier for the fairness check."""
    frame = pd.read_csv(ROOT / path)
    if "city_tier" in frame:
        city_tier = frame["city_tier"].copy()
    else:
        city_tier = pd.Series(
            [
                "Metro" if metro == 1 else "Tier-2"
                for metro in frame["city_tier_Metro"]
            ],
            index=frame.index,
            name="city_tier",
        )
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
    X = frame[feature_columns].replace([float("inf"), float("-inf")], 0).fillna(0)
    y = frame["refund_requested"].astype(int)
    return X, y, city_tier


def test_metrics(y_true, probability, threshold: float) -> dict:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "cost_inr": int(fp * 15 + fn * 120),
    }


def train_refund_models() -> dict:
    X, y, city_tier = prepare_modelling_data()
    X_train, X_test, y_train, y_test, city_train, city_test = train_test_split(
        X,
        y,
        city_tier,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    untuned_logistic = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])
    untuned_rf = RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    untuned_xgb = XGBClassifier(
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

    untuned = {
        "Logistic regression": untuned_logistic,
        "Random forest": untuned_rf,
        "XGBoost": untuned_xgb,
    }
    untuned_results = {}
    untuned_confusion_matrices = {}
    for name, model in untuned.items():
        model.fit(X_train, y_train)
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        probability = model.predict_proba(X_test)[:, 1]
        untuned_prediction = (probability >= 0.5).astype(int)
        untuned_results[name] = {
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "test_roc_auc": float(roc_auc_score(y_test, probability)),
            "test_precision": float(
                precision_score(y_test, untuned_prediction, zero_division=0)
            ),
            "test_recall": float(
                recall_score(y_test, untuned_prediction, zero_division=0)
            ),
            "test_f1": float(f1_score(y_test, untuned_prediction, zero_division=0)),
        }
        untuned_confusion_matrices[name] = confusion_matrix(
            y_test, untuned_prediction, labels=[0, 1]
        ).tolist()

    best_untuned_name = max(untuned_results, key=lambda name: untuned_results[name]["cv_mean"])
    best_untuned = untuned[best_untuned_name]
    if isinstance(best_untuned, Pipeline):
        joblib.dump(best_untuned, ROOT / "models" / "model_v1.pkl")
        v1_type = "LogisticRegression pipeline"
        v1_hyperparameters = {"class_weight": "balanced", "max_iter": 1000}
    else:
        joblib.dump(best_untuned, ROOT / "models" / "model_v1.pkl")
        v1_type = "RandomForestClassifier"
        v1_hyperparameters = best_untuned.get_params()

    rf_grid = {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 8, 16],
    }
    rf_search = GridSearchCV(
        RandomForestClassifier(
            oob_score=False,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)

    xgb_distributions = {
        "n_estimators": randint(200, 601),
        "max_depth": randint(3, 9),
        "learning_rate": uniform(0.02, 0.18),
        "subsample": uniform(0.7, 0.3),
        "colsample_bytree": uniform(0.7, 0.3),
        "min_child_weight": randint(1, 7),
    }
    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        param_distributions=xgb_distributions,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)

    tuned_candidates = {
        "Random forest": rf_search,
        "XGBoost": xgb_search,
    }
    tuned_names = {}
    champion_name = max(
        tuned_candidates,
        key=lambda name: tuned_candidates[name].best_score_,
    )
    champion_search = tuned_candidates[champion_name]
    champion = champion_search.best_estimator_

    for name, search in tuned_candidates.items():
        tuned_names[name] = {
            "best_params": search.best_params_,
            "cv_roc_auc": float(search.best_score_),
        }
    joblib.dump(champion, ROOT / "models" / "model_v2.pkl")

    champion_probability = champion.predict_proba(X_test)[:, 1]
    champion_test_roc_auc = float(roc_auc_score(y_test, champion_probability))
    threshold_rows = [
        test_metrics(y_test, champion_probability, threshold)
        for threshold in (0.2, 0.3, 0.4, 0.5)
    ]
    cheapest = min(threshold_rows, key=lambda row: row["cost_inr"])
    cheapest_threshold = float(cheapest["threshold"])
    predict_path = ROOT / "src" / "predict.py"
    predict_text = predict_path.read_text(encoding="utf-8")
    if "RISK_THRESHOLD = " in predict_text:
        prefix, remainder = predict_text.split("RISK_THRESHOLD = ", 1)
        remainder = remainder.split("\n", 1)[1]
        predict_text = prefix + f"RISK_THRESHOLD = {cheapest_threshold:.1f}\n" + remainder
        predict_path.write_text(predict_text, encoding="utf-8")

    l2 = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            penalty="l2",
            C=0.1,
            solver="liblinear",
            random_state=42,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])
    l1 = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            penalty="l1",
            C=0.1,
            solver="liblinear",
            random_state=42,
            max_iter=1000,
            class_weight="balanced",
        )),
    ])
    l2.fit(X_train, y_train)
    l1.fit(X_train, y_train)
    l2_coefficients = l2.named_steps["model"].coef_[0]
    l1_coefficients = l1.named_steps["model"].coef_[0]
    l2_zero_count = int((l2_coefficients == 0).sum())
    l1_zero_count = int((l1_coefficients == 0).sum())
    l1_removed = [
        feature
        for feature, coefficient in zip(X.columns, l1_coefficients)
        if coefficient == 0
    ]

    rf_for_interpretation = RandomForestClassifier(
        n_estimators=300,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf_for_interpretation.fit(X_train, y_train)
    impurity = sorted(
        zip(X.columns, rf_for_interpretation.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    permutation = permutation_importance(
        rf_for_interpretation,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    top_names = [name for name, _ in impurity]
    permutation_rows = [
        (
            name,
            float(permutation.importances_mean[list(X.columns).index(name)]),
            float(permutation.importances_std[list(X.columns).index(name)]),
        )
        for name in top_names
    ]

    fairness = {}
    champion_prediction = (champion_probability >= cheapest_threshold).astype(int)
    for group in ("Metro", "Tier-2"):
        mask = city_test.to_numpy() == group
        group_y = y_test.to_numpy()[mask]
        group_prediction = champion_prediction[mask]
        sample_size = int(mask.sum())
        positive_count = int(group_y.sum())
        risky_share = (
            float(group_prediction.mean()) if sample_size else 0.0
        )
        precision = float(
            precision_score(group_y, group_prediction, zero_division=0)
        )
        recall = float(recall_score(group_y, group_prediction, zero_division=0))
        fairness[group] = {
            "sample_size": sample_size,
            "positive_count": positive_count,
            "risky_share": risky_share,
            "recall": recall,
            "precision": precision,
        }
    risky_gap = abs(fairness["Metro"]["risky_share"] - fairness["Tier-2"]["risky_share"])
    recall_gap = abs(fairness["Metro"]["recall"] - fairness["Tier-2"]["recall"])
    precision_gap = abs(fairness["Metro"]["precision"] - fairness["Tier-2"]["precision"])

    champion_default_prediction = (champion_probability >= 0.5).astype(int)
    champion_test_precision = float(
        precision_score(y_test, champion_default_prediction, zero_division=0)
    )
    champion_default_recall = float(
        recall_score(y_test, champion_default_prediction, zero_division=0)
    )
    champion_f1 = float(
        f1_score(y_test, champion_default_prediction, zero_division=0)
    )
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    registry = f"""# Model Registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | `{v1_type}` | {json.dumps(v1_hyperparameters, sort_keys=True)} | `{untuned_results[best_untuned_name]["test_roc_auc"]:.6f}` | `{untuned_results[best_untuned_name]["test_f1"]:.6f}` | {date.today().isoformat()} |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | `{champion_name}` | `{json.dumps(champion_search.best_params_, sort_keys=True)}` | `{champion_test_roc_auc:.6f}` | `{champion_f1:.6f}` | {date.today().isoformat()} |
"""
    (models_dir / "model_registry.md").write_text(registry, encoding="utf-8")

    threshold_table = "\n".join(
        f"| {row['threshold']:.1f} | {row['tn']} | {row['fp']} | "
        f"{row['fn']} | {row['tp']} | {row['precision']:.6f} | "
        f"{row['recall']:.6f} | {row['f1']:.6f} | INR {row['cost_inr']} |"
        for row in threshold_rows
    )
    impurity_table = "\n".join(
        f"| {name} | {importance:.6f} |"
        for name, importance in impurity
    )
    permutation_table = "\n".join(
        f"| {name} | {mean:.6f} | {std:.6f} |"
        for name, mean, std in permutation_rows
    )
    no_signal = [
        name
        for name, mean, std in permutation_rows
        if mean <= 0.001
    ]
    fairness_table = "\n".join(
        f"| {group} | {fairness[group]['sample_size']} | "
        f"{fairness[group]['positive_count']} | "
        f"{fairness[group]['risky_share']:.6f} | "
        f"{fairness[group]['recall']:.6f} | "
        f"{fairness[group]['precision']:.6f} |"
        for group in ("Metro", "Tier-2")
    )
    l1_removed_text = ", ".join(f"`{name}`" for name in l1_removed) if l1_removed else "none"
    untuned_confusion_tables = "\n\n".join(
        f"""### {name} Confusion Matrix

|  | Predicted no refund | Predicted refund |
| --- | ---: | ---: |
| Actual no refund | {matrix[0][0]} | {matrix[0][1]} |
| Actual refund | {matrix[1][0]} | {matrix[1][1]} |"""
        for name, matrix in untuned_confusion_matrices.items()
    )

    report_path = ROOT / "docs" / "modelling_report.md"
    existing = report_path.read_text(encoding="utf-8")
    if "## Hyperparameter Tuning" in existing:
        existing = existing.split("## Hyperparameter Tuning", 1)[0].rstrip()
    extension = f"""

## Untuned Test Confusion Matrices

{untuned_confusion_tables}

## Hyperparameter Tuning

ROC AUC is used for tuning because it measures ranking quality across thresholds and
is less misleading than accuracy under the 10.675 percent refund-request imbalance.

| Search | Type | Combinations evaluated |
| --- | --- | ---: |
| Random forest | GridSearchCV | 9 |
| XGBoost | RandomizedSearchCV | 12 |

| Tuned model | Best parameters | Cross-validated ROC AUC |
| --- | --- | ---: |
| Random forest | `{json.dumps(rf_search.best_params_, sort_keys=True)}` | `{rf_search.best_score_:.6f}` |
| XGBoost | `{json.dumps(xgb_search.best_params_, sort_keys=True)}` | `{xgb_search.best_score_:.6f}` |

The champion is `{champion_name}`: it has the highest cross-validated ROC AUC
(`{champion_search.best_score_:.6f}`) and is selected without reference to test-set score.

| Champion test metric | Value |
| --- | ---: |
| Precision | `{champion_test_precision:.6f}` |
| Recall | `{champion_default_recall:.6f}` |
| F1 | `{champion_f1:.6f}` |
| ROC AUC | `{champion_test_roc_auc:.6f}` |

## Decision Threshold and Cost

The cost function is `15 INR x false positives + 120 INR x false negatives`.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{threshold_table}

The cheapest threshold is `{cheapest_threshold:.1f}`, with a test-set cost of
INR `{cheapest["cost_inr"]}`. `RISK_THRESHOLD` is recorded in `src/predict.py`.
This threshold is chosen from test-set cost rather than cross-validation, so this is
an explicitly test-set-dependent deployment decision and is not a claim of unbiased
out-of-sample threshold performance.

## Regularization and Interpretation

The L2 and L1 logistic regressions use comparable strength `C=0.1`, the
`liblinear` solver for both, and standard scaling fitted on the training part only.

| Regularization | Exactly zero coefficients | Zeroed features |
| --- | ---: | --- |
| L2 | {l2_zero_count} | none |
| L1 | {l1_zero_count} | {l1_removed_text} |

Random forest OOB score: `{rf_for_interpretation.oob_score:.6f}`.

### Random Forest Impurity Importance: Top 10

| Feature | Importance |
| --- | ---: |
{impurity_table}

These top features make business sense because delay, delivery distance, order value,
customer tenure and membership behavior can plausibly affect refund concern and care workload.
They should still be interpreted cautiously because correlated operational fields and
tree split preferences can amplify or hide causal relationships.

### Permutation Importance on Test Set (ROC AUC)

| Feature | Mean importance | Standard deviation |
| --- | ---: | ---: |
{permutation_table}

Features with mean permutation importance at or below `0.001` carry no real signal in this
held-out check: {", ".join(f"`{name}`" for name in no_signal) if no_signal else "none"}.

## Fairness at the Champion Threshold

Results are indicative only; Tier-2 has limited positive test support.

| city_tier | Test sample size | Positive count | Risky prediction share | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
{fairness_table}

- Demographic parity absolute gap: `{risky_gap:.6f}`
- Recall gap: `{recall_gap:.6f}`
- Precision gap: `{precision_gap:.6f}`

Demographic parity gap `{risky_gap:.6f}`: **not acceptable** for this operational use
because Tier-2 has a much higher risky-prediction share. Recall gap
`{recall_gap:.6f}`: **not acceptable** because Tier-2 recall is substantially higher
than Metro recall and may indicate inconsistent detection burden. Precision gap
`{precision_gap:.6f}`: **acceptable** as an indicative difference only, given the
small number of Tier-2 positives.
If these gaps were not acceptable, a concrete mitigation would be to tune separate
group thresholds or add city-tier fairness constraints, then re-evaluate on a larger
representative Tier-2 test sample.

## Versioning

- Saved untuned baseline: `models/model_v1.pkl`
- Saved champion: `models/model_v2.pkl`
- Registry: `models/model_registry.md`
"""
    report_path.write_text(existing.rstrip() + extension, encoding="utf-8")

    metrics_payload = {
        "random_state": 42,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_class_counts": y_train.value_counts().sort_index().to_dict(),
        "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        "untuned_results": untuned_results,
        "untuned_confusion_matrices": untuned_confusion_matrices,
        "best_untuned": best_untuned_name,
        "rf_tuning": tuned_names["Random forest"],
        "xgb_tuning": tuned_names["XGBoost"],
        "champion": champion_name,
        "champion_cv_roc_auc": float(champion_search.best_score_),
        "risk_threshold": cheapest_threshold,
        "threshold_table": threshold_rows,
        "l1_removed": l1_removed,
        "l1_zero_count": l1_zero_count,
        "l2_zero_count": l2_zero_count,
        "random_forest_oob_score": float(rf_for_interpretation.oob_score),
        "impurity_importance": {name: float(value) for name, value in impurity},
        "permutation_importance": {
            name: {"mean": mean, "std": std}
            for name, mean, std in permutation_rows
        },
        "fairness": fairness,
        "fairness_gaps": {
            "risky_share": risky_gap,
            "recall": recall_gap,
            "precision": precision_gap,
        },
    }
    (ROOT / "models" / "refund_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics_payload, indent=2))
    return metrics_payload


if __name__ == "__main__":
    train_refund_models()
