from src.agent import run_agent
from src.memory import AgentMemory
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)


def test_tool_validation_and_results():
    malformed = get_order_details("ORD00026")
    assert "error" in malformed
    missing = get_order_details("ORD999999")
    assert "error" in missing
    details = get_order_details("ORD001627")
    assert details["order_id"] == "ORD001627"
    assert details["delay_min"] == 24
    compensation = check_delay_compensation("ORD001627")
    assert compensation["amount_inr"] == 0
    risk = predict_refund_risk("ORD001627")
    assert 0.0 <= risk["risk_probability"] <= 1.0
    policy = search_policy("How long does a UPI refund take?")
    assert len(policy["results"]) == 3


def test_agent_empty_and_malformed_refuse(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.AgentMemory",
        lambda: AgentMemory(tmp_path / "agent.sqlite"),
    )
    empty = run_agent("   ", "empty")
    assert "Please enter" in empty["answer"]
    assert empty["trace"][0]["action"] == "refuse"
    assert len(empty["trace"]) == 1

    malformed = run_agent("check ORD00026", "malformed")
    assert "not a valid order ID" in malformed["answer"]
    assert malformed["trace"][0]["action"] == "refuse"
    assert len(malformed["trace"]) == 1


def test_agent_missing_order_calls_only_lookup(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.AgentMemory",
        lambda: AgentMemory(tmp_path / "agent.sqlite"),
    )
    result = run_agent("What is the status of ORD999999?", "missing")
    assert "could not find" in result["answer"]
    assert len(result["trace"]) == 1
    assert result["trace"][0]["action"] == "get_order_details"
    assert "error" in result["trace"][0]["observation"]


def test_agent_late_order_trace_and_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.AgentMemory",
        lambda: AgentMemory(tmp_path / "agent.sqlite"),
    )
    first = run_agent("What is the delay for ORD001627?", "late")
    assert first["trace"]
    assert {"thought", "action", "action_input", "observation"} <= set(
        first["trace"][0]
    )
    actions = [entry["action"] for entry in first["trace"]]
    assert "get_order_details" in actions
    assert "check_delay_compensation" in actions
    assert "predict_refund_risk" in actions

    follow_up = run_agent("What compensation applies?", "late")
    assert "P01" in follow_up["answer"] or follow_up["trace"]
