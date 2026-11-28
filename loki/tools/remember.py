"""Memory tools: let the model save, look up, list and delete facts about you."""
from __future__ import annotations

import re

from ..config import settings
from ..memory import Memory, OllamaEmbedder
from .registry import tool

_memory: Memory | None = None

# Memory is plain text on disk, so never keep secrets in it.
SECRET_PATTERNS = [
    re.compile(r"\b(password|passcode|pin|otp|cvv|api[ _-]?key|secret key|token)\b", re.I),
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),  # card-number-like digit runs
    re.compile(r"\b\d{3}[ -]?\d{3}[ -]?\d{3}\b"),  # SIN-like (Canada)
]


def get_memory() -> Memory:
    global _memory
    if _memory is None:
        embedder = OllamaEmbedder(settings.embed_model, settings.ollama_host, settings.keep_alive)
        _memory = Memory(settings.memory_path, embedder)
    return _memory


def set_memory(memory: Memory | None) -> None:
    """Swap the memory store (used by tests)."""
    global _memory
    _memory = memory


def looks_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


@tool()
def remember_fact(fact: str) -> str:
    """Save a fact about the user for future conversations. Only use when the user asks you to remember something.

    Args:
        fact: One short, self-contained sentence, e.g. "The user's manager is Sarah".
    """
    if looks_secret(fact):
        return "Refused: that looks like a password, number or other secret. Memory must not store secrets."
    saved = get_memory().add(fact)
    return f"Saved to memory (#{saved.id}): {saved.text}"


@tool()
def recall(query: str) -> str:
    """Look up saved facts about the user related to a question.

    Args:
        query: What to look for, e.g. "manager" or "favourite food".
    """
    facts = get_memory().search(query, k=5)
    if not facts:
        return f"Nothing in memory about '{query}'."
    return "\n".join(f"#{f.id}: {f.text} (saved {f.created_at})" for f in facts)


@tool()
def list_memories() -> str:
    """List everything saved in memory, with ids. Use for "what do you know about me?" or "what do you remember?"."""
    facts = get_memory().all()
    if not facts:
        return "Memory is empty."
    return "\n".join(f"#{f.id}: {f.text}" for f in facts[-30:])


@tool(dangerous=True)
def forget_fact(fact_id: int) -> str:
    """Delete one saved fact by its id. Requires user confirmation.

    Args:
        fact_id: The number shown by list_memories or recall, e.g. 3.
    """
    return f"Deleted memory #{fact_id}." if get_memory().delete(int(fact_id)) else f"No memory with id #{fact_id}."
