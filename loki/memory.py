"""Long-term memory: facts LOKI keeps between sessions.

Storage is a single SQLite file (~/.config/loki/memory.db), outside the repo
so your personal facts never reach GitHub.

Finding the right fact for a question is the hard part. Two strategies:
- Keyword overlap: simple, always works, but "my boss" won't match "manager".
- Embeddings (semantic search): see `Embedder` below. Used when available.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "my", "me", "i", "you", "your", "of", "to", "in",
    "on", "for", "and", "or", "what", "who", "whom", "when", "where", "how", "do", "does", "did",
    "it", "that", "this", "with", "at", "be", "about", "remember", "tell", "know",
}  # fmt: skip


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w.rstrip("s") for w in words if w not in STOPWORDS and len(w) > 1}


class Embedder(Protocol):
    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        """Return one vector per text. kind is "query" or "document"."""


class OllamaEmbedder:
    """Turns text into a vector (a list of numbers) that captures its meaning.

    Texts with similar meaning get vectors pointing in similar directions, so
    "who's my boss?" lands close to "My manager is Sarah" even with no shared
    words. nomic-embed-text is small (~270 MB) and runs locally in Ollama.
    """

    PREFIX = {"query": "search_query: ", "document": "search_document: "}  # what nomic expects

    def __init__(self, model: str, host: str, keep_alive: str = "2m"):
        import ollama

        self.model = model
        self.keep_alive = keep_alive
        self.client = ollama.Client(host=host, timeout=30)

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        inputs = [self.PREFIX[kind] + t for t in texts]
        response = self.client.embed(model=self.model, input=inputs, keep_alive=self.keep_alive)
        return np.asarray(response.embeddings, dtype=np.float32)


def cosine(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine similarity: 1.0 = same direction (same meaning), ~0 = unrelated."""
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    return (matrix @ vector) / np.where(norms == 0, 1, norms)


@dataclass
class Fact:
    id: int
    text: str
    created_at: str
    score: float = 0.0


class Memory:
    # Below this similarity a fact is treated as unrelated. Tuned for nomic-embed-text.
    MIN_SIMILARITY = 0.55

    def __init__(self, path: Path, embedder: Embedder | None = None):
        self.embedder = embedder
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS facts ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT,"
            " text TEXT NOT NULL,"
            " created_at TEXT NOT NULL,"
            " embedding BLOB)"
        )
        self.db.commit()

    def add(self, text: str) -> Fact:
        created = datetime.now().strftime("%Y-%m-%d %H:%M")
        cur = self.db.execute("INSERT INTO facts (text, created_at) VALUES (?, ?)", (text.strip(), created))
        self.db.commit()
        fact = Fact(cur.lastrowid, text.strip(), created)
        self._embed_missing()
        return fact

    def _embed_missing(self) -> None:
        """Compute and store vectors for facts that don't have one yet."""
        if self.embedder is None:
            return
        rows = self.db.execute("SELECT id, text FROM facts WHERE embedding IS NULL").fetchall()
        if not rows:
            return
        try:
            vectors = self.embedder.embed([text for _, text in rows], "document")
        except Exception:
            return  # embedding model unavailable: keyword search still works
        self.db.executemany(
            "UPDATE facts SET embedding = ? WHERE id = ?",
            [(vec.astype(np.float32).tobytes(), fid) for (fid, _), vec in zip(rows, vectors)],
        )
        self.db.commit()

    def all(self) -> list[Fact]:
        rows = self.db.execute("SELECT id, text, created_at FROM facts ORDER BY id").fetchall()
        return [Fact(*row) for row in rows]

    def delete(self, fact_id: int) -> bool:
        cur = self.db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.db.commit()
        return cur.rowcount > 0

    def search(self, query: str, k: int = 3) -> list[Fact]:
        """Most relevant facts: by meaning if embeddings work, else by keywords."""
        if self.embedder is not None:
            try:
                return self.semantic_search(query, k)
            except Exception:
                pass  # e.g. Ollama not running; fall back below
        return self.keyword_search(query, k)

    def semantic_search(self, query: str, k: int = 3) -> list[Fact]:
        self._embed_missing()
        rows = self.db.execute(
            "SELECT id, text, created_at, embedding FROM facts WHERE embedding IS NOT NULL"
        ).fetchall()
        if not rows:
            raise LookupError("no facts have embeddings yet")  # let search() use keywords
        matrix = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
        query_vec = self.embedder.embed([query], "query")[0]
        scores = cosine(matrix, query_vec)
        ranked = sorted(zip(rows, scores), key=lambda pair: pair[1], reverse=True)
        return [
            Fact(row[0], row[1], row[2], float(score)) for row, score in ranked[:k] if score >= self.MIN_SIMILARITY
        ]

    def keyword_search(self, query: str, k: int = 3) -> list[Fact]:
        """Facts ranked by how many keywords they share with the query."""
        q = keywords(query)
        if not q:
            return []
        scored = []
        for fact in self.all():
            overlap = len(q & keywords(fact.text))
            if overlap:
                fact.score = overlap / len(q)
                scored.append(fact)
        scored.sort(key=lambda f: f.score, reverse=True)
        return scored[:k]
