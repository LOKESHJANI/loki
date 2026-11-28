import pytest

from loki.memory import Memory
from loki.tools import REGISTRY, remember


@pytest.fixture(autouse=True)
def temp_memory(tmp_path):
    remember.set_memory(Memory(tmp_path / "m.db"))  # keyword search, no Ollama
    yield
    remember.set_memory(None)


def test_remember_recall_list_forget():
    assert "Saved to memory (#1)" in remember.remember_fact("The user's manager is Sarah")
    assert "manager is Sarah" in remember.recall("manager")
    assert "#1: The user's manager is Sarah" in remember.list_memories()
    assert remember.forget_fact(1) == "Deleted memory #1."
    assert remember.list_memories() == "Memory is empty."


@pytest.mark.parametrize(
    "secret",
    ["My Gmail password is hunter2", "Card 4111 1111 1111 1111", "My SIN is 123 456 789", "my api key is abc"],
)
def test_secrets_are_refused(secret):
    assert remember.remember_fact(secret).startswith("Refused")
    assert remember.list_memories() == "Memory is empty."


def test_ordinary_numbers_are_fine():
    assert "Saved" in remember.remember_fact("The user's gym is open until 9 pm")


def test_forget_needs_confirmation():
    assert REGISTRY["forget_fact"].dangerous is True
    assert REGISTRY["remember_fact"].dangerous is False
