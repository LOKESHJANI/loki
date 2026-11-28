"""Memory tests use a temporary database file; nothing touches your real memory."""
import numpy as np
import pytest

from loki.memory import Memory, keywords

# A tiny fake "meaning space": each text maps to a direction by its topic.
TOPICS = {"work": ["manager", "boss", "job", "work"], "food": ["tea", "coffee", "drink"], "home": ["live", "home"]}


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts, kind):
        self.calls += 1
        vecs = []
        for t in texts:
            v = np.array([sum(w in t.lower() for w in words) for words in TOPICS.values()], dtype=np.float32)
            vecs.append(v + 0.01)
        return np.stack(vecs)


class BrokenEmbedder:
    def embed(self, texts, kind):
        raise ConnectionError("ollama not running")


@pytest.fixture
def mem(tmp_path):
    return Memory(tmp_path / "memory.db")


def test_add_list_delete(mem):
    a = mem.add("My manager is Sarah")
    b = mem.add("I prefer tea over coffee")
    assert [f.text for f in mem.all()] == ["My manager is Sarah", "I prefer tea over coffee"]
    assert mem.delete(a.id) is True
    assert mem.delete(a.id) is False
    assert [f.id for f in mem.all()] == [b.id]


def test_memory_persists_across_instances(tmp_path):
    Memory(tmp_path / "m.db").add("My car is a blue Civic")
    assert Memory(tmp_path / "m.db").all()[0].text == "My car is a blue Civic"


def test_keyword_search_ranks_by_overlap(mem):
    mem.add("My manager is Sarah")
    mem.add("Sarah likes hiking")
    mem.add("I live in Antigonish")
    results = mem.search("who is my manager Sarah")
    assert results[0].text == "My manager is Sarah"
    assert mem.search("where do I live")[0].text == "I live in Antigonish"
    assert mem.search("quantum physics") == []


def test_keywords_ignore_filler_and_plurals():
    assert keywords("What are my favourite books?") == {"favourite", "book"}


def test_semantic_search_matches_meaning_not_words(tmp_path):
    mem = Memory(tmp_path / "m.db", embedder=FakeEmbedder())
    mem.add("My manager is Sarah")
    mem.add("I prefer tea")
    mem.add("I live in Antigonish")
    top = mem.search("who is my boss?", k=1)  # no shared keyword with "manager"
    assert top[0].text == "My manager is Sarah"
    assert top[0].score > 0.9


def test_unrelated_facts_are_filtered_by_similarity(tmp_path):
    mem = Memory(tmp_path / "m.db", embedder=FakeEmbedder())
    mem.add("I prefer tea")
    assert mem.search("where is my job?") == []


def test_falls_back_to_keywords_when_embedder_fails(tmp_path):
    mem = Memory(tmp_path / "m.db", embedder=BrokenEmbedder())
    mem.add("My manager is Sarah")  # stored even though embedding failed
    assert mem.search("manager")[0].text == "My manager is Sarah"


def test_vectors_are_computed_once_and_stored(tmp_path):
    emb = FakeEmbedder()
    mem = Memory(tmp_path / "m.db", embedder=emb)
    mem.add("My manager is Sarah")
    before = emb.calls
    mem.search("boss")
    mem.search("boss")
    assert emb.calls == before + 2  # only the queries are embedded again
