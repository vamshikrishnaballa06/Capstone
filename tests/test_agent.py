from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory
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


def test_agent_empty_and_malformed_refuse():
    empty = run_agent("   ", "empty", Memory())
    assert "Please enter" in empty["answer"]
    assert empty["trace"][0]["action"] == "refuse"
    assert len(empty["trace"]) == 1

    malformed = run_agent("check ORD00026", "malformed", Memory())
    assert "not a valid order ID" in malformed["answer"]
    assert malformed["trace"][0]["action"] == "refuse"
    assert len(malformed["trace"]) == 1


def test_agent_missing_order_calls_only_lookup():
    result = run_agent("What is the status of ORD999999?", "missing", Memory())
    assert "could not find" in result["answer"]
    assert len(result["trace"]) == 1
    assert result["trace"][0]["action"] == "get_order_details"
    assert "error" in result["trace"][0]["observation"]


def test_agent_late_order_trace_and_memory():
    memory = Memory()
    first = run_agent("What is the delay for ORD001627?", "late", memory)
    assert first["trace"]
    assert {"thought", "action", "action_input", "observation"} <= set(
        first["trace"][0]
    )
    actions = [entry["action"] for entry in first["trace"]]
    assert "get_order_details" in actions
    assert "check_delay_compensation" in actions
    assert "predict_refund_risk" in actions

    follow_up = run_agent("What compensation applies?", "late", memory)
    assert "P01" in follow_up["answer"] or follow_up["trace"]


def test_memory_key_facts_history_guard_and_recall():
    memory = Memory()
    memory.add_turn("user", "Hi, I am Aarav from Pune.")
    memory.add_turn("AI", "Hello Aarav.")
    memory.add_turn("user", "My order ORD000266 was very late.")
    memory.add_turn("AI", "I will check that order.")

    assert memory.key_facts["name"] == "Aarav"
    assert memory.key_facts["city"] == "Pune"
    assert memory.key_facts["last_order_id"] == "ORD000266"

    for index in range(12):
        memory.add_turn("user", f"extra message number {index} " + ("word " * 20))
    view = memory.history_for_prompt()
    token_count = sum(len(turn["text"].split()) for turn in view)
    assert token_count <= MAX_CONTEXT_TOKENS
    assert len(view) < len(memory.buffer)

    recalls = memory.recall("which order did I complain about?", k=2)
    assert recalls
    assert all("turn_number" in turn for turn in recalls)


def test_scripted_key_facts_and_recall():
    memory = Memory()
    turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
    ]
    for index, text in enumerate(turns, 1):
        run_agent(text, "script-key", memory)
    key_answer = run_agent(
        "Remind me which order I complained about and what is my name?",
        "script-key",
        memory,
    )
    assert "Aarav" in key_answer["answer"]
    assert "ORD000266" in key_answer["answer"]

    recall_answer = run_agent(
        "What did I ask earlier about changing my number?",
        "script-key",
        memory,
    )
    assert "turn 6" in recall_answer["answer"]
    assert "0.555209" in recall_answer["answer"]


def test_eight_scenario_results():
    scenario_expectations = [
        ("ORD000266 was delivered so late, what do I get?", 104, 100),
        ("Order ORD000047 arrived late", 58, 50),
        ("ORD000009 reached after a long wait", 30, 50),
        ("ORD000001 was a bit late", 29, 0),
        ("ORD000002 was fine, just checking the status", 8, 0),
    ]
    for message, expected_delay, expected_amount in scenario_expectations:
        result = run_agent(message, "scenario", Memory())
        assert str(expected_delay) in result["answer"]
        assert str(expected_amount) in result["answer"]

    missing = run_agent("ORD999999 never reached me", "missing", Memory())
    assert [entry["action"] for entry in missing["trace"]] == ["get_order_details"]
    malformed = run_agent("Where is ORD00026?", "malformed", Memory())
    assert [entry["action"] for entry in malformed["trace"]] == ["refuse"]
    card = run_agent("How long does a card refund take?", "card", Memory())
    assert [entry["action"] for entry in card["trace"]] == ["search_policy"]
    assert "[P02]" in card["answer"]
