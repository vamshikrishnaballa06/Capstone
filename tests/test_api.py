from pydantic import ValidationError
import pandas as pd

from app import app, PredictRiskRequest, TriageRequest, AskRequest
from src.predict import predict_batch


def test_required_routes_exist():
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/predict-risk" in paths
    assert "/triage" in paths
    assert "/ask" in paths


def test_predict_request_schema_rejects_unknown_fields():
    payload = {
        "order_id": "ORD000266",
        "customer_id": "C0861",
        "order_date": "08-05-2026",
        "order_hour": 22,
        "city": "Bengaluru",
        "city_tier": "Metro",
        "cuisine_category": "North Indian",
        "membership_level": "Gold",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 2,
        "order_value_inr": 406,
        "delivery_distance_km": 2.5,
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "restaurant_rating": 3.7,
        "customer_age": 35,
        "customer_tenure_days": 899,
        "orders_last_90d": 15,
        "avg_order_value_inr": 338,
        "unknown": "bad",
    }
    try:
        PredictRiskRequest.model_validate(payload)
        assert False, "unknown field should be rejected"
    except ValidationError:
        pass


def test_blank_triage_and_ask_are_rejected():
    try:
        TriageRequest.model_validate({"ticket_text": "   "})
        assert False, "blank triage text should be rejected"
    except ValidationError:
        pass


def test_predict_batch_output_contract(tmp_path):
    cleaned = pd.read_csv("data/processed/orders_clean.csv").head(10)
    input_path = tmp_path / "orders.csv"
    output_path = tmp_path / "predictions.csv"
    cleaned.to_csv(input_path, index=False)

    result = predict_batch(input_path, output_path)
    assert len(result) == 10
    assert "refund_probability" in result.columns
    assert "risk_flag" in result.columns
    assert result["risk_flag"].isin([True, False]).all()
    assert output_path.exists()


def test_predict_one_batch_agreement():
    import numpy as np

    from src.predict import predict_one

    cleaned = pd.read_csv("data/processed/orders_clean.csv").head(20)
    batch_result = predict_batch(
        cleaned,
        "data/processed/_temporary_agreement.csv",
    )
    single_probabilities = np.array([
        predict_one(row.to_dict())
        for _, row in cleaned.iterrows()
    ])
    batch_probabilities = batch_result["refund_probability"].to_numpy()
    assert np.max(np.abs(single_probabilities - batch_probabilities)) <= 1e-9

    try:
        AskRequest.model_validate({"message": "   ", "session_id": "s1"})
        assert False, "blank ask message should be rejected"
    except ValidationError:
        pass
