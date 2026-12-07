"""Adapter tests: fake SDK clients record the request and return canned replies,
so no API keys or network are needed."""
from types import SimpleNamespace as NS

from loki.brain import ClaudeBrain

HISTORY = [
    {"role": "system", "content": "You are LOKI."},
    {"role": "user", "content": "time and weather?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "function": {"name": "get_datetime", "arguments": {}}},
            {"id": "c2", "function": {"name": "web_search", "arguments": {"query": "weather"}}},
        ],
    },
    {"role": "tool", "content": "10 AM", "tool_name": "get_datetime", "tool_call_id": "c1"},
    {"role": "tool", "content": "Sunny", "tool_name": "web_search", "tool_call_id": "c2"},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": "Get the time.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]


class FakeAnthropic:
    def __init__(self, content):
        self.sent = None
        outer = self

        class Messages:
            def create(self, **kwargs):
                outer.sent = kwargs
                return NS(content=content)

        self.messages = Messages()


def test_claude_request_format():
    fake = FakeAnthropic([NS(type="text", text="It's 10 AM and sunny.")])
    out = ClaudeBrain("claude-x", client=fake).chat(HISTORY, TOOLS)
    assert out == {"content": "It's 10 AM and sunny.", "tool_calls": []}
    sent = fake.sent
    assert sent["system"] == "You are LOKI."
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    uses = sent["messages"][1]["content"]
    assert [b["type"] for b in uses] == ["tool_use", "tool_use"] and uses[1]["input"] == {"query": "weather"}
    results = sent["messages"][2]["content"]  # both results merged into one user message
    assert [(r["tool_use_id"], r["content"]) for r in results] == [("c1", "10 AM"), ("c2", "Sunny")]
    assert sent["tools"][0] == {
        "name": "get_datetime",
        "description": "Get the time.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    }


def test_claude_tool_use_reply_is_normalised():
    fake = FakeAnthropic(
        [NS(type="text", text="Checking."), NS(type="tool_use", id="tu_1", name="get_datetime", input={})]
    )
    out = ClaudeBrain("claude-x", client=fake).chat(HISTORY[:2], TOOLS)
    assert out == {"content": "Checking.", "tool_calls": [{"id": "tu_1", "name": "get_datetime", "arguments": {}}]}


class FakeOpenAI:
    def __init__(self, message):
        self.sent = None
        outer = self

        class Completions:
            def create(self, **kwargs):
                outer.sent = kwargs
                return NS(choices=[NS(message=message)])

        self.chat = NS(completions=Completions())


def test_openai_request_format():
    from loki.brain import OpenAIBrain

    fake = FakeOpenAI(NS(content="Done.", tool_calls=None))
    assert OpenAIBrain("gpt-x", client=fake).chat(HISTORY, TOOLS) == {"content": "Done.", "tool_calls": []}
    msgs = fake.sent["messages"]
    assert msgs[0] == {"role": "system", "content": "You are LOKI."}
    call = msgs[2]["tool_calls"][1]
    assert call == {"id": "c2", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "weather"}'}}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "10 AM"}
    assert fake.sent["tools"] == TOOLS  # OpenAI uses the same schema shape as Ollama


def test_openai_tool_call_reply_parses_json_arguments():
    from loki.brain import OpenAIBrain

    calls = [NS(id="call_9", function=NS(name="web_search", arguments='{"query": "news"}')),
             NS(id="call_10", function=NS(name="get_datetime", arguments="not json"))]
    out = OpenAIBrain("gpt-x", client=FakeOpenAI(NS(content=None, tool_calls=calls))).chat(HISTORY[:2], TOOLS)
    assert out["tool_calls"] == [
        {"id": "call_9", "name": "web_search", "arguments": {"query": "news"}},
        {"id": "call_10", "name": "get_datetime", "arguments": {}},
    ]


def _settings(**kw):
    from loki.config import Settings

    s = Settings()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_factory_picks_each_brain(monkeypatch):
    import pytest

    from loki import brain as b

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert isinstance(b.make_brain(_settings(brain="claude")), b.ClaudeBrain)
    assert isinstance(b.make_brain(_settings(brain="openai")), b.OpenAIBrain)
    with pytest.raises(b.BrainConfigError, match="Unknown"):
        b.make_brain(_settings(brain="skynet"))


def test_factory_explains_missing_api_key(monkeypatch):
    import pytest

    from loki import brain as b

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(b.BrainConfigError, match="ANTHROPIC_API_KEY"):
        b.make_brain(_settings(brain="claude"))
