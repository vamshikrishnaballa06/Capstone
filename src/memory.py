"""Conversation, key-fact, and vector memory for the Part E agent."""

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


MAX_CONTEXT_TOKENS = 150


class Memory:
    def __init__(self):
        self.buffer: List[Dict[str, str]] = []
        self.key_facts: Dict[str, str] = {}
        self.vector_turns: List[Dict[str, object]] = []
        self._embedding_model: Optional[SentenceTransformer] = None

    @property
    def embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedding_model

    def extract_key_facts(self, role: str, text: str) -> None:
        if role != "user":
            return

        name_match = re.search(
            r"(?:I am|My name is)\s+([A-Za-z][A-Za-z'-]*)",
            text,
            flags=re.IGNORECASE,
        )
        if name_match:
            self.key_facts["name"] = name_match.group(1)

        city_match = re.search(
            r"\bfrom\s+([A-Za-z][A-Za-z'-]*)",
            text,
            flags=re.IGNORECASE,
        )
        if city_match:
            self.key_facts["city"] = city_match.group(1)

        order_match = re.search(r"\bORD\d{6}\b", text, flags=re.IGNORECASE)
        if order_match:
            self.key_facts["last_order_id"] = order_match.group(0).upper()

    def add_turn(self, role: str, text: str) -> None:
        normalized_role = "AI" if role.lower() in {"ai", "assistant"} else "user"
        self.buffer.append({"role": normalized_role, "text": str(text)})
        self.extract_key_facts(normalized_role, str(text))

        if normalized_role == "user":
            vector = self.embedding_model.encode(
                [str(text)],
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
            turn_number = len(
                [turn for turn in self.vector_turns if turn["role"] == "user"]
            ) + 1
            self.vector_turns.append({
                "turn_number": turn_number,
                "role": "user",
                "text": str(text),
                "vector": vector,
            })

    def history_for_prompt(self) -> list[dict]:
        selected = []
        used_tokens = 0
        for turn in reversed(self.buffer):
            turn_tokens = len(str(turn["text"]).split())
            if used_tokens + turn_tokens > MAX_CONTEXT_TOKENS:
                break
            selected.append(turn)
            used_tokens += turn_tokens
        selected.reverse()
        return selected

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator == 0:
            return 0.0
        return float(np.dot(a, b) / denominator)

    def recall(self, query: str, k: int = 2) -> list[dict]:
        if not self.vector_turns:
            return []
        query_vector = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        scored = [
            {
                "turn_number": int(turn["turn_number"]),
                "text": str(turn["text"]),
                "score": self._cosine(query_vector, turn["vector"]),
            }
            for turn in self.vector_turns
        ]
        scored.sort(key=lambda item: (-item["score"], item["turn_number"]))
        return scored[:k]

    def key_facts_for_prompt(self) -> dict:
        return {
            "name": self.key_facts.get("name", ""),
            "city": self.key_facts.get("city", ""),
            "last_order_id": self.key_facts.get("last_order_id", ""),
        }
