"""Prompt construction and deterministic mock policy answers."""

from pathlib import Path
import re

from src.rag import MIN_SCORE, retrieve


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"


def build_prompt(query: str, chunks: list[dict], history=None) -> str:
    static_prompt = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    context_lines = []
    for chunk in chunks:
        source = str(chunk.get("chunk_id", "UNKNOWN"))
        if source not in {"MEMORY"} and not source.startswith("P"):
            source = f"[{source}]"
        elif source == "MEMORY":
            source = "[MEMORY]"
        else:
            source = f"[{source}]"
        context_lines.append(f"{source} {chunk['text']}")

    history_text = ""
    if history:
        if isinstance(history, (list, tuple)):
            history_text = "\n".join(
                str(item) for item in history
            )
        else:
            history_text = str(history)

    context_text = "\n".join(context_lines) if context_lines else "[INSUFFICIENT_CONTEXT]"
    memory_block = f"Memory\n{history_text}\n\n" if history_text else ""
    return (
        static_prompt.rstrip()
        + "\n\nGoal\n"
        + f"Answer this care-policy question: {query}\n\n"
        + "Context\n"
        + context_text
        + "\n\n"
        + memory_block
        + "Constraint\n"
        + "Answer only from the context, cite the policy ID, say plainly when the "
        + "context does not contain the answer, and keep the answer under 80 words.\n\n"
        + "Format\n"
        + "Answer sentence(s) ending with the source tag in square brackets.\n"
        + "Use exactly `No policy found for this question.` when the context is insufficient."
    )


def _parse_context(prompt: str) -> tuple[str, str]:
    context_match = re.search(
        r"(?m)^Context\n(\[(?:P\d{2}|MEMORY|INSUFFICIENT_CONTEXT)\].*?)"
        r"(?=\n\n(?:Memory\n|Constraint\n|Format\n))",
        prompt,
        flags=re.DOTALL,
    )
    context = context_match.group(1).strip() if context_match else ""
    if "[INSUFFICIENT_CONTEXT]" in context:
        return "", ""
    context_lines = context.splitlines()
    first_line = context_lines[0].strip()
    source_match = re.match(r"\[(P\d{2}|MEMORY)\]\s*(.*)", first_line)
    if not source_match:
        return "", ""
    source = source_match.group(1)
    first_text = source_match.group(2).strip()
    remaining_lines = context_lines[1:]
    if first_text.startswith("## "):
        text_parts = []
        for line in remaining_lines:
            if re.match(r"\[(P\d{2}|MEMORY)\]", line):
                break
            text_parts.append(line)
    elif first_text:
        text_parts = [first_text]
        for line in remaining_lines:
            if re.match(r"\[(P\d{2}|MEMORY)\]", line):
                break
            text_parts.append(line)
    else:
        text_parts = []
        for line in remaining_lines:
            if re.match(r"\[(P\d{2}|MEMORY)\]", line):
                break
            text_parts.append(line)
    text = " ".join(part.strip() for part in text_parts if part.strip())
    return source, text


def mock_llm(prompt: str) -> str:
    source, text = _parse_context(prompt)
    if not source:
        return "No policy found for this question."
    return f"{text} [{source}]"


def answer(query: str, history=None) -> dict:
    chunks = retrieve(query, k=3)
    if not chunks or chunks[0]["score"] < MIN_SCORE:
        top_score = chunks[0]["score"] if chunks else 0.0
        chunks = [{
            "chunk_id": "INSUFFICIENT_CONTEXT",
            "text": "No applicable policy was retrieved.",
        }]
        prompt = build_prompt(query, chunks, history)
        prompt = prompt.replace(
            "[INSUFFICIENT_CONTEXT] No applicable policy was retrieved.",
            "[INSUFFICIENT_CONTEXT]",
        )
        return {
            "answer": mock_llm(prompt),
            "chunks": [],
            "top_score": top_score,
        }

    prompt = build_prompt(query, chunks, history)
    return {
        "answer": mock_llm(prompt),
        "chunks": chunks,
        "top_score": chunks[0]["score"],
    }