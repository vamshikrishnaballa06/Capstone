"""Plain Python tools used by the Part E care agent."""

from pathlib import Path
import re

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve
from src.text import classify_ticket


ROOT = Path(__file__).resolve().parents[1]
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


def get_order_details(order_id: str) -> dict:
    """Look up a clean order and return delivery, payment, and membership facts."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id):
        return {"error": "Malformed order ID. Use the form ORD followed by exactly six digits."}

    frame = pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv")
    matches = frame.loc[frame["order_id"] == order_id]
    if matches.empty:
        return {"error": f"Order {order_id} was not found."}

    row = matches.iloc[0]
    return {
        "order_id": order_id,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 exactly to a known order's delivery delay."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id):
        return {"error": "Malformed order ID. Use the form ORD followed by exactly six digits."}
    details = get_order_details(order_id)
    if "error" in details:
        return {"error": details["error"]}

    delay = details["delay_min"]
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0
    return {
        "order_id": order_id,
        "delay_min": delay,
        "amount_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build one cleaned order and score it with the champion model v2."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.fullmatch(order_id):
        return {"error": "Malformed order ID. Use the form ORD followed by exactly six digits."}

    frame = pd.read_csv(ROOT / "data" / "processed" / "orders_clean.csv")
    matches = frame.loc[frame["order_id"] == order_id]
    if matches.empty:
        return {"error": f"Order {order_id} was not found."}

    probability = predict_one(matches.iloc[0].to_dict(), version="v2")
    return {
        "order_id": order_id,
        "risk_probability": probability,
        "above_risk_threshold": probability >= RISK_THRESHOLD,
        "threshold": RISK_THRESHOLD,
    }


def search_policy(query: str) -> dict:
    """Retrieve the top three policy chunks for a care-policy question."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": results,
    }