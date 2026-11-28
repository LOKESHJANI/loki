"""Memory tests use a temporary database file; nothing touches your real memory."""
import pytest

from loki.memory import Memory, keywords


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
