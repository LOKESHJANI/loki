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

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "my", "me", "i", "you", "your", "of", "to", "in",
    "on", "for", "and", "or", "what", "who", "whom", "when", "where", "how", "do", "does", "did",
    "it", "that", "this", "with", "at", "be", "about", "remember", "tell", "know",
}  # fmt: skip


def keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w.rstrip("s") for w in words if w not in STOPWORDS and len(w) > 1}


@dataclass
class Fact:
    id: int
    text: str
    created_at: str
    score: float = 0.0


class Memory:
    def __init__(self, path: Path):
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
        return Fact(cur.lastrowid, text.strip(), created)

    def all(self) -> list[Fact]:
        rows = self.db.execute("SELECT id, text, created_at FROM facts ORDER BY id").fetchall()
        return [Fact(*row) for row in rows]

    def delete(self, fact_id: int) -> bool:
        cur = self.db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.db.commit()
        return cur.rowcount > 0

    def search(self, query: str, k: int = 3) -> list[Fact]:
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
