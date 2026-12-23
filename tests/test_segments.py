from pathlib import Path

import joblib
import pandas as pd

from src.segments import build_customer_table, build_segments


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
