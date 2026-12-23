from src.data import clean_orders, read_orders
from src.features import build_features


def test_clean_orders_contract():
    raw = read_orders("data/raw/orders.csv")
    cleaned = clean_orders(raw)
    assert len(cleaned) == 4000
    assert cleaned.isna().sum().sum() == 0
    assert cleaned["order_id"].is_unique


def test_features_contract():
    raw = read_orders("data/raw/orders.csv")
    cleaned = clean_orders(raw)
    featured = build_features(cleaned)
    required = {
        "order_month", "order_dayofweek", "is_weekend", "delay_min",
        "delay_ratio", "value_per_item", "distance_band",
        "membership_level_code", "customer_id", "order_id", "refund_requested",
    }
    assert required.issubset(featured.columns)
    assert featured["distance_band"].isna().sum() == 0
    expected_codes = {"Basic": 0, "Silver": 1, "Gold": 2}
    actual_codes = featured.groupby("membership_level")["membership_level_code"].first().to_dict()
    assert actual_codes == expected_codes
    for column in ("city_tier", "cuisine_category", "payment_mode", "weather"):
        assert any(name.startswith(f"{column}_") for name in featured.columns)
