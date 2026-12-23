"""Load Part B refund-risk models and score cleaned orders."""

from pathlib import Path
from typing import Dict
from functools import lru_cache

import joblib
import pandas as pd

from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.4


@lru_cache(maxsize=1)
def _cleaned_order_stats():
    cleaned = pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv")
    return {
        "customer_age": cleaned["customer_age"].median(),
        "restaurant_rating": cleaned["restaurant_rating"].median(),
        "order_value_q3": cleaned["order_value_inr"].quantile(0.75),
    }


@lru_cache(maxsize=1)
def _customer_segments():
    return pd.read_csv(ROOT / "data" / "processed" / "customer_segments.csv")


def load_model(version: str = "v2"):
    """Load model_v1.pkl or model_v2.pkl."""
    normalized = str(version).lower().replace("model_", "").replace(".pkl", "")
    if normalized == "":
        raise ValueError("Version must be 'v1' or 'v2'")
    if normalized not in {"v1", "v2"}:
        raise ValueError("Version must be 'v1' or 'v2'")
    path = ROOT / "models" / f"model_{normalized}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)


def _prepare_order_features(order: Dict) -> pd.DataFrame:
    row = pd.DataFrame([order])
    if "refund_requested" in row:
        row = row.drop(columns=["refund_requested"])

    for column in [
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
    ]:
        if column in row:
            row[column] = pd.to_numeric(row[column], errors="coerce")

    if "order_date" in row:
        row["order_date"] = pd.to_datetime(
            row["order_date"],
            format="%d-%m-%Y",
            errors="coerce",
        )
        if row["order_date"].isna().all():
            row["order_date"] = pd.to_datetime(
                row["order_date"],
                errors="coerce",
            )

    stats = _cleaned_order_stats()
    row["customer_age"] = row["customer_age"].fillna(stats["customer_age"])
    row["restaurant_rating"] = row["restaurant_rating"].fillna(stats["restaurant_rating"])
    row = build_features(row)

    mapping_path = ROOT / "data" / "processed" / "customer_segments.csv"
    if "customer_id" not in row:
        raise ValueError("order_dict must include customer_id")
    mapping = _customer_segments()
    segment_row = mapping.loc[mapping["customer_id"] == str(row.iloc[0]["customer_id"])]
    if segment_row.empty:
        raise ValueError("customer_id not found in customer_segments.csv")
    segment = int(segment_row.iloc[0]["segment"])
    for segment_id in (0, 1, 2):
        row[f"segment_{segment_id}"] = int(segment == segment_id)
    return row


def predict_one(order_dict: Dict, version: str = "v2", model=None) -> float:
    """Return refund probability for one cleaned order dictionary."""
    model = model or load_model(version)
    row = _prepare_order_features(order_dict)
    if not hasattr(model, "feature_names_in_"):
        raise AttributeError("Loaded model does not expose feature_names_in_")
    row = row.reindex(columns=list(model.feature_names_in_), fill_value=0)
    row = row.replace([float("inf"), float("-inf")], 0).fillna(0)
    for column in row.columns:
        if pd.api.types.is_bool_dtype(row[column].dtype):
            row[column] = row[column].astype(int)
        elif str(row[column].dtype).startswith("object"):
            row[column] = pd.to_numeric(row[column], errors="coerce").fillna(0)
    return float(model.predict_proba(row)[0, 1])


def predict_batch(input_csv: str | Path, output_csv: str | Path, version: str = "v2") -> pd.DataFrame:
    """Score every row in input_csv and write a refund-risk output CSV."""
    output_path = Path(output_csv)
    if isinstance(input_csv, pd.DataFrame):
        frame = input_csv.copy()
    else:
        frame = pd.read_csv(input_csv)
    model = load_model(version)
    probabilities = [
        predict_one(row.to_dict(), version=version, model=model)
        for _, row in frame.iterrows()
    ]
    result = frame.copy()
    result["refund_probability"] = probabilities
    result["risk_band"] = pd.cut(
        result["refund_probability"],
        bins=[-float("inf"), RISK_THRESHOLD, 0.65, float("inf")],
        labels=["Low", "Medium", "High"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["risk_flag"] = result["refund_probability"] >= RISK_THRESHOLD
    result.to_csv(output_path, index=False)
    return result