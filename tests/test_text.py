from src.text import clean_text, preprocess
from src.text import build_bow_tfidf, tfidf_manual
from src.text import classify_ticket, encode_tickets
import joblib
import json
from pathlib import Path
import torch
import pandas as pd
import re


def test_clean_text_removes_required_patterns():
    ticket = (
        "I was charged, please help!!! "
        "order #ORD000123 "
        "@support #worstservice "
        "https://help.example.com/t/123 "
        "Code 987"
    )
    assert clean_text(ticket) == (
        "i was charged please help code"
    )


def test_clean_text_normalizes_case_and_order_reference():
    cleaned = clean_text("CARD WAS CHARGED, order #ORD000123, 2026")
    assert cleaned == "card was charged"


def test_preprocess_removes_stop_words_and_stems():
    processed = preprocess("The delivery partner is circling and the orders are delayed")
    assert "the" not in processed
    assert "partner" in processed
    assert "circl" in processed
    assert "delay" in processed


def test_bow_tfidf_shapes_and_manual_score():
    corpus, count_vectorizer, bow_matrix, tfidf_matrix = build_bow_tfidf()
    assert len(corpus) == 900
    assert count_vectorizer.vocabulary_
    assert bow_matrix.shape == (900, len(count_vectorizer.vocabulary_))
    assert tfidf_matrix.shape == bow_matrix.shape

    score = tfidf_manual(corpus, 0, "refund")
    assert score >= 0.0


def test_ticket_classifier_artifacts_and_routing():
    assert Path("models/ticket_tfidf_v1.pkl").exists()
    assert Path("models/ticket_mlp_v1.pt").exists()

    embeddings = encode_tickets(["the order is late"])
    assert embeddings.shape[1] == 384

    choice = json.loads(
        Path("models/ticket_classifier_choice.json").read_text(encoding="utf-8")
    )
    assert choice["classifier"] == "Sentence embeddings + PyTorch MLP"

    category, confidence = classify_ticket("my order is late")
    assert category in {
        "app_or_account",
        "food_quality",
        "late_delivery",
        "payment_failure",
        "refund_status",
        "wrong_or_missing_item",
    }
    assert 0.0 <= confidence <= 1.0


def test_cleaning_all_tickets_and_exact_acceptance_routing():
    tickets = pd.read_csv("data/raw/tickets.csv")
    cleaned = tickets["ticket_text"].map(clean_text)
    assert len(cleaned) == 900
    assert not cleaned.str.contains(
        r"https?://|[@#]|ORD\d{6}|[^a-z\s]|\d",
        regex=True,
        case=False,
    ).any()

    category, confidence = classify_ticket(
        "my order has not arrived and it is late"
    )
    assert category == "late_delivery"
    assert 0.0 <= confidence <= 1.0
