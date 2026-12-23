import json
from pathlib import Path

import numpy as np

from src.rag import (
    cosine_sim,
    embed_chunks,
    fixed_chunks,
    retrieve,
    section_chunks,
    verify_cosine_similarity,
)
from src.rag import evaluate_retrieval, hallucination_audit
from src.llm import answer, build_prompt, mock_llm


def test_chunk_counts_and_fixed_boundaries():
    sections = section_chunks()
    fixed = fixed_chunks()
    assert len(sections) == 12
    assert len(fixed) == 15
    assert sections[0]["chunk_id"] == "P01"
    assert sections[-1]["chunk_id"] == "P12"
    assert all(len(chunk["text"]) <= 200 for chunk in fixed)


def test_embedding_dimensions_and_cosine_verification():
    section_vectors = embed_chunks(section_chunks())
    fixed_vectors = embed_chunks(fixed_chunks())
    assert section_vectors.shape == (12, 384)
    assert fixed_vectors.shape == (15, 384)
    assert verify_cosine_similarity(section_vectors, fixed_vectors, 20) <= 1e-6


def test_section_store_and_retrieval():
    store_path = Path("data/processed/policy_section_store.json")
    assert store_path.exists()
    entries = json.loads(store_path.read_text(encoding="utf-8"))
    assert len(entries) == 12
    assert all(set(entry) == {"chunk_id", "text", "vector"} for entry in entries)
    assert all(len(entry["vector"]) == 384 for entry in entries)

    results = retrieve(
        "How long does a UPI refund take?",
        k=3,
        store=entries,
    )
    assert len(results) == 3
    assert results[0]["chunk_id"] == "P02"
    assert [item["score"] for item in results] == sorted(
        [item["score"] for item in results],
        reverse=True,
    )


def test_cosine_sim_known_vectors():
    assert cosine_sim(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert cosine_sim(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == -1.0


def test_evaluation_12_questions():
    result = evaluate_retrieval()
    assert len(result["rows"]) == 12
    assert result["section"]["hit3"] <= 12
    assert result["fixed"]["hit1"] <= 12
    assert result["keyword"]["hit1"] <= 12


def test_prompt_mock_and_answer():
    chunk = {
        "chunk_id": "P05",
        "text": "If money is deducted but the order is not confirmed, the amount is reversed within 48 hours.",
    }
    prompt = build_prompt(
        "How long for a failed UPI payment?",
        [chunk],
        history=["Customer: I used UPI."],
    )
    for label in ("Goal", "Context", "Constraint", "Format", "Example"):
        assert label in prompt
    mock_answer = mock_llm(prompt)
    assert "[P05]" in mock_answer
    assert "48 hours" in mock_answer

    insufficient_prompt = build_prompt(
        "What is the weather today?",
        [{"chunk_id": "INSUFFICIENT_CONTEXT", "text": ""}],
    )
    assert mock_llm(insufficient_prompt) == "No policy found for this question."

    result = answer("How long does a UPI refund take?")
    assert "[P02]" in result["answer"]


def test_hallucination_audit_counts():
    audit = hallucination_audit()
    assert len(audit["rows"]) == 15
    assert audit["correct_policy_count"] == 10
    assert audit["refused_count"] == 3
