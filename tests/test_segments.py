from pathlib import Path

import joblib
import pandas as pd
import json
from sklearn.model_selection import train_test_split

from src.segments import build_customer_table, build_segments
from src.train import prepare_modelling_data
from src.predict import RISK_THRESHOLD, load_model, predict_one, predict_batch


def test_customer_table_has_one_row_per_customer():
    features = pd.read_csv("data/processed/orders_features.csv")
    customers = build_customer_table(features)
    assert len(customers) == 1048
    assert customers["customer_id"].is_unique


def test_segmentation_artifacts_contract(tmp_path):
    features = pd.read_csv("data/processed/orders_features.csv")
    orders, mapping, profile, metrics, artifacts = build_segments(features)

    assert len(orders) == 4000
    assert len(mapping) == 1048
    assert mapping["customer_id"].is_unique
    assert set(metrics["k"]) == {2, 3, 4, 5, 6}
    assert len(profile) == 3
    assert artifacts["k"] == 3
    assert artifacts["scaler"].n_features_in_ == 3
    assert artifacts["kmeans"].n_clusters == 3


def test_saved_segmenter_and_profile(tmp_path):
    segmenter_path = Path("models/segmenter.pkl")
    mapping_path = Path("data/processed/customer_segments.csv")
    profile_path = Path("data/processed/segment_profiles.csv")

    assert segmenter_path.exists()
    assert mapping_path.exists()
    assert profile_path.exists()

    segmenter = joblib.load(segmenter_path)
    mapping = pd.read_csv(mapping_path)
    profile = pd.read_csv(profile_path)
    assert segmenter["k"] == 3
    assert len(mapping) == 1048
    assert set(profile["business_name"]) == {
        "New Light",
        "Loyal Established",
        "High-Value Frequent",
    }


def test_modelling_split_and_segment_encoding():
    X, y, city_tier = prepare_modelling_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    assert len(X_train) == 3200
    assert len(X_test) == 800
    assert y_train.value_counts().to_dict() == {0: 2858, 1: 342}
    assert y_test.value_counts().to_dict() == {0: 715, 1: 85}
    assert {"segment_0", "segment_1", "segment_2"}.issubset(X.columns)
    assert "order_id" not in X.columns
    assert "customer_id" not in X.columns
    assert "refund_requested" not in X.columns


def test_predict_one_and_batch(tmp_path):
    cleaned = pd.read_csv("data/processed/orders_clean.csv").iloc[0].to_dict()
    cleaned.pop("refund_requested")

    probability = predict_one(cleaned, version="v1")
    assert 0.0 <= probability <= 1.0
    probability = predict_one(cleaned, version="v2")
    assert 0.0 <= probability <= 1.0

    input_path = tmp_path / "orders.csv"
    output_path = tmp_path / "predictions.csv"
    pd.DataFrame([cleaned]).to_csv(input_path, index=False)
    result = predict_batch(input_path, output_path, version="v2")
    assert len(result) == 1
    assert "refund_probability" in result.columns
    assert output_path.exists()


def test_model_registry_threshold_and_loaders():
    assert load_model("v1") is not None
    assert load_model("v2") is not None

    with open("models/refund_metrics.json", "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    cheapest = min(metrics["threshold_table"], key=lambda row: row["cost_inr"])
    assert RISK_THRESHOLD == cheapest["threshold"]
