"""Session memory for the Part E care agent."""

from pathlib import Path
import sqlite3
from typing import List, Dict, Any


class AgentMemory:
    def __init__(
        self,
        db_path: str | Path = "data/processed/agent_memory.sqlite",
        limit: int = 20,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add(self, session: str, role: str, content: str) -> None:
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO agent_messages(session, role, content) VALUES (?, ?, ?)",
                (session, role, content),
            )
            connection.execute(
                """
                DELETE FROM agent_messages
                WHERE id IN (
                    SELECT id FROM agent_messages
                    WHERE session = ?
                    ORDER BY id DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (session, self.limit),
            )

    def get(self, session: str) -> List[Dict[str, str]]:
        with sqlite3.connect(self.db_path) as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM agent_messages
                WHERE session = ?
                ORDER BY id ASC
                """,
                (session,),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in rows]

    def remember_order(self, session: str, order_id: str) -> None:
        self.add(session, "key_fact", f"order_id={order_id}")

    def get_remembered_order(self, session: str) -> str | None:
        for item in reversed(self.get(session)):
            if item["role"] == "key_fact" and item["content"].startswith("order_id="):
                return item["content"].split("=", 1)[1]
        return None