"""FastAPI application for the Swiggy Care Copilot."""

from typing import Dict

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory


app = FastAPI(
    title="Swiggy Care Copilot",
    version="1.0",
)

SESSION_MEMORIES: Dict[str, Memory] = {}


class PredictRiskRequest(BaseModel):
    order_id: str = Field(min_length=9, max_length=9, pattern=r"^ORD\d{6}$")
    customer_id: str = Field(min_length=5, max_length=5, pattern=r"^C\d{4}$")
    order_date: str = Field(pattern=r"^\d{2}-\d{2}-\d{4}$")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1)
    order_value_inr: int = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(ge=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=0)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: int = Field(ge=0)
    is_high_value_order: bool = False

    model_config = {"extra": "forbid"}


class TriageRequest(BaseModel):
    ticket_text: str = Field(min_length=1)

    model_config = {"extra": "forbid"}

    @field_validator("ticket_text")
    @classmethod
    def ticket_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("ticket_text must not be blank")
        return value


class AskRequest(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1, max_length=128)

    model_config = {"extra": "forbid"}

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": "model_v2.pkl",
    }


@app.post("/predict-risk")
def predict_risk(request: PredictRiskRequest):
    probability = predict_one(request.model_dump(), version="v2")
    return {
        "risk_probability": probability,
        "threshold": RISK_THRESHOLD,
        "flag": probability >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(request: TriageRequest):
    category, confidence = classify_ticket(request.ticket_text)
    return {
        "category": category,
        "confidence": confidence,
    }


@app.post("/ask")
def ask(request: AskRequest):
    memory = SESSION_MEMORIES.setdefault(request.session_id, Memory())
    return run_agent(request.message, request.session_id, memory=memory)
