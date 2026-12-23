"""Policy chunking, embedding, persistence, and retrieval for Part D."""

from pathlib import Path
import json
import re
from typing import Iterable

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
STORE_PATH = ROOT / "data" / "processed" / "policy_section_store.json"


def section_chunks(policy_path: str | Path = POLICY_PATH) -> list[dict]:
    text = Path(policy_path).read_text(encoding="utf-8")
    matches = list(re.finditer(r"^## (P\d{2}) - ([^\n]+)\n", text, flags=re.MULTILINE))
    chunks = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        original = text[start:end].strip()
        chunks.append({
            "chunk_id": match.group(1),
            "text": original,
        })
    return chunks


def fixed_chunks(
    policy_path: str | Path = POLICY_PATH,
    size: int = 200,
) -> list[dict]:
    text = Path(policy_path).read_text(encoding="utf-8")
    return [
        {
            "chunk_id": f"F{i + 1:03d}",
            "text": text[start:start + size],
        }
        for i, start in enumerate(range(0, len(text), size))
    ]


def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: Iterable[dict]) -> np.ndarray:
    chunks = list(chunks)
    model = load_embedding_model()
    vectors = model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    if vectors.shape[1] != 384:
        raise AssertionError(
            f"Expected 384 embedding columns, got {vectors.shape[1]}"
        )
    return vectors


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity using dot product and vector magnitudes."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def verify_cosine_similarity(
    section_vectors: np.ndarray,
    fixed_vectors: np.ndarray,
    pairs: int = 20,
) -> float:
    rng = np.random.default_rng(42)
    largest_difference = 0.0
    vector_pools = [section_vectors, fixed_vectors]

    for pool_index in range(pairs):
        pool = vector_pools[pool_index % len(vector_pools)]
        if len(pool) < 2:
            continue
        first, second = rng.choice(len(pool), size=2, replace=False)
        manual = cosine_sim(pool[first], pool[second])
        sklearn_value = float(
            cosine_similarity(pool[first:first + 1], pool[second:second + 1])[0, 0]
        )
        largest_difference = max(
            largest_difference,
            abs(manual - sklearn_value),
        )
    return largest_difference


def save_section_store(
    policy_path: str | Path = POLICY_PATH,
    store_path: str | Path = STORE_PATH,
) -> list[dict]:
    chunks = section_chunks(policy_path)
    vectors = embed_chunks(chunks)
    entries = [
        {
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "vector": vectors[index].tolist(),
        }
        for index, chunk in enumerate(chunks)
    ]
    store_path = Path(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return entries


def load_store(store_path: str | Path = STORE_PATH) -> list[dict]:
    store_path = Path(store_path)
    if not store_path.exists():
        return save_section_store(store_path=store_path)
    return json.loads(store_path.read_text(encoding="utf-8"))


def retrieve(
    query: str,
    k: int = 3,
    store: list[dict] | str | Path | None = None,
) -> list[dict]:
    if store is None:
        entries = load_store()
    elif isinstance(store, (str, Path)):
        entries = load_store(store)
    else:
        entries = store

    if k < 1:
        raise ValueError("k must be at least 1")

    model = load_embedding_model()
    query_vector = model.encode([query], convert_to_numpy=True)[0]
    scored = []
    for entry in entries:
        vector = np.asarray(entry["vector"], dtype=float)
        scored.append({
            "chunk_id": entry["chunk_id"],
            "text": entry["text"],
            "score": cosine_sim(query_vector, vector),
        })
    scored.sort(key=lambda item: (-item["score"], item["chunk_id"]))
    return scored[:k]