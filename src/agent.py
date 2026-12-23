"""Part E care agent implementing Perceive, Reason, Act and Observe."""

from pathlib import Path
import re
from typing import Dict, Any

from src.memory import AgentMemory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)
from src.llm import build_prompt, mock_llm


ORDER_ID_RE = re.compile(r"\bORD\d{6}\b")
MALFORMED_ORDER_RE = re.compile(r"\bORD[A-Za-z0-9]*\b", re.IGNORECASE)
ANY_ORDER_TOKEN_RE = re.compile(r"\bORD[A-Za-z0-9]*\b", re.IGNORECASE)


def run_agent(message: str, session: str) -> dict:
    memory = AgentMemory()
    trace = []

    if not isinstance(message, str) or not message.strip():
        answer = "Please enter a message so I can help."
        trace.append({
            "thought": "The input is empty or whitespace-only, so no tool should be called.",
            "action": "refuse",
            "action_input": {"message": message},
            "observation": "Empty message refused.",
        })
        memory.add(session, "user", "" if message is None else str(message))
        memory.add(session, "assistant", answer)
        return {"answer": answer, "trace": trace}

    category, confidence = classify_ticket(message)
    raw_order_ids = ORDER_ID_RE.findall(message)
    perceived_order_id = raw_order_ids[0].upper() if raw_order_ids else None
    perceived = {
        "raw_text": message,
        "order_id": perceived_order_id,
        "ticket_category": category,
        "confidence": confidence,
    }

    malformed_match = next(
        (
            token
            for token in ANY_ORDER_TOKEN_RE.findall(message)
            if not ORDER_ID_RE.fullmatch(token.upper())
        ),
        None,
    )
    if malformed_match:
        malformed = malformed_match.upper()
        answer = (
            f"Sorry, `{malformed}` is not a valid order ID. "
            "Please use the form ORD followed by exactly six digits."
        )
        trace.append({
            "thought": "The message contains a malformed order ID, so validation must refuse before tool calls.",
            "action": "refuse",
            "action_input": {"order_id": malformed},
            "observation": "Malformed order ID refused.",
        })
        memory.add(session, "user", message)
        memory.add(session, "assistant", answer)
        return {"answer": answer, "trace": trace}

    text = message.lower()
    lateness_or_compensation = any(
        word in text
        for word in (
            "late", "delay", "delayed", "compensation",
            "wait", "eta", "long",
        )
    )
    remembered_order = memory.get_remembered_order(session)
    order_id = perceived_order_id
    if order_id is None and lateness_or_compensation and remembered_order:
        order_id = remembered_order

    policy_question = any(
        word in text
        for word in (
            "policy", "refund", "cancel", "coupon", "promo",
            "gold", "cash", "payment", "upi", "debit",
            "missing", "wrong", "cold", "late", "delay",
            "number", "sim", "app", "escalate", "unresolved",
            "how", "when", "what", "which", "can", "do",
        )
    )
    if "compensation" in text and remembered_order:
        policy_question = False

    actions = []
    thought_parts = [
        f"The perceived category is {category}.",
        f"The referenced order ID is {order_id or 'none'}.",
    ]
    if order_id:
        actions.append(("get_order_details", order_id))
        actions.append(("check_delay_compensation", order_id))
        actions.append(("predict_refund_risk", order_id))
    if policy_question:
        actions.append(("search_policy", message))

    if not actions:
        thought_parts.append("No explicit tool rule matches, so the agent will answer directly.")
    elif policy_question and order_id:
        thought_parts.append("Policy retrieval and order-specific tools are both applicable.")
    elif policy_question:
        thought_parts.append("A policy-question rule applies.")
    else:
        thought_parts.append("The valid order ID applies order and compensation tools.")

    observations = []
    tool_chunks = []
    for action, action_input in actions:
        if action == "get_order_details":
            observation = get_order_details(action_input)
            memory_key = action_input if "error" not in observation else None
            if memory_key:
                memory.remember_order(session, memory_key)
        elif action == "check_delay_compensation":
            observation = check_delay_compensation(action_input)
        elif action == "predict_refund_risk":
            observation = predict_refund_risk(action_input)
        elif action == "search_policy":
            observation = search_policy(action_input)
        else:
            observation = {"error": "Unknown tool"}

        if action == "get_order_details" and "error" in observation:
            trace.append({
                "thought": "A well-formed order ID was supplied, but lookup returned not found.",
                "action": action,
                "action_input": action_input,
                "observation": observation,
            })
            answer = (
                f"Sorry, I could not find order `{action_input}`. "
                "Please check the order ID and try again."
            )
            memory.add(session, "user", message)
            memory.add(session, "assistant", answer)
            return {"answer": answer, "trace": trace}

        trace.append({
            "thought": " ".join(thought_parts),
            "action": action,
            "action_input": action_input,
            "observation": observation,
        })
        observations.append((action, observation))

        if action == "search_policy":
            for result in observation["results"]:
                tool_chunks.append({
                    "chunk_id": result["chunk_id"],
                    "text": result["text"],
                })
        elif action in {"get_order_details", "check_delay_compensation", "predict_refund_risk"}:
            if action == "check_delay_compensation" and "error" not in observation:
                tool_chunks.append({
                    "chunk_id": "P01",
                    "text": str(observation),
                })
            else:
                tool_chunks.append({
                    "chunk_id": "MEMORY",
                    "text": str(observation),
                })

    if not observations:
        tool_chunks.append({
            "chunk_id": "MEMORY",
            "text": "No tool result is available; answer only from the user's message.",
        })

    memory_text = [
        f"{item['role']}: {item['content']}"
        for item in memory.get(session)[-6:]
    ]
    prompt = build_prompt(message, tool_chunks, history=memory_text)
    answer = mock_llm(prompt)

    memory.add(session, "user", message)
    memory.add(session, "assistant", answer)
    return {"answer": answer, "trace": trace}