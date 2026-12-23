from src.text import clean_text, preprocess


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
