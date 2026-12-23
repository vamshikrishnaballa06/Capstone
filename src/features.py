import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = features["order_dayofweek"].isin([5, 6])

    features["delay_min"] = (
        features["actual_delivery_min"] - features["promised_eta_min"]
    )
    features["delay_ratio"] = features["delay_min"] / features["promised_eta_min"]
    features["value_per_item"] = features["order_value_inr"] / features["items_count"]

    distance_edges = [-float("inf"), 2.0, 5.0, 8.0, float("inf")]
    distance_labels = ["Very Short", "Short", "Medium", "Long"]
    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=distance_edges,
        labels=distance_labels,
        include_lowest=True,
        right=True,
    )
    if features["distance_band"].isna().any():
        raise ValueError("Every delivery_distance_km value must receive a distance_band")

    membership_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    features["membership_level_code"] = features["membership_level"].map(membership_map)
    if features["membership_level_code"].isna().any():
        raise ValueError("Unknown membership_level value")

    nominal_columns = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    features = pd.get_dummies(features, columns=nominal_columns, dtype=int)
    return features
