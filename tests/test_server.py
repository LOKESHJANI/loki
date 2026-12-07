"""Dashboard tests: a real FastAPI app over a test WebSocket, with a scripted brain."""
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from loki.agent import Agent
from loki.server import create_app
from loki.tools.registry import tool

ORIGIN = {"origin": "http://127.0.0.1:8765"}


class ScriptedBrain:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools):
        return self.replies.pop(0)


def reply(content="", calls=None):
    return {"content": content, "tool_calls": calls or []}


def make_client(replies, tools=None):
    def factory(confirm, on_event):
        return Agent(ScriptedBrain(replies), confirm=confirm, on_event=on_event, tools=tools)

    return TestClient(create_app(agent_factory=factory, port=8765))


def receive_until(ws, kind):
    seen = []
    while True:
        msg = ws.receive_json()
        seen.append(msg)
        if msg["type"] == kind:
            return msg, seen


def test_page_is_served():
    client = make_client([])
    response = client.get("/")
    assert response.status_code == 200 and "LOKI" in response.text


def test_ask_streams_events_then_answer():
    client = make_client(
        [reply(calls=[{"name": "get_datetime", "arguments": {}}]), reply("It's noon.")]
    )
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.send_json({"type": "ask", "text": "time?"})
        answer, seen = receive_until(ws, "answer")
        assert answer["text"] == "It's noon."
        kinds = [m.get("kind") for m in seen if m["type"] == "event"]
        assert kinds[:2] == ["tool", "result"]
        assert seen[0] == {"type": "status", "busy": True}


@pytest.mark.parametrize("allow, expected", [(True, "wrote it"), (False, "declined")])
def test_dangerous_tool_waits_for_browser_approval(allow, expected):
    written = []

    @tool(dangerous=True)
    def scribble(note: str) -> str:
        """Test-only dangerous tool."""
        written.append(note)
        return "wrote it"

    tools = {"scribble": __import__("loki.tools", fromlist=["REGISTRY"]).REGISTRY.pop("scribble")}
    client = make_client(
        [reply(calls=[{"name": "scribble", "arguments": {"note": "hi"}}]), reply("done")], tools=tools
    )
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.send_json({"type": "ask", "text": "scribble"})
        confirm, _ = receive_until(ws, "confirm")
        assert confirm["tool"] == "scribble" and confirm["args"] == {"note": "hi"}
        ws.send_json({"type": "approve", "id": confirm["id"], "allow": allow})
        result, _ = receive_until(ws, "event")  # tool event comes first
        if result["kind"] == "tool":
            result, _ = receive_until(ws, "event")
        assert expected in result["text"]
        receive_until(ws, "answer")
    assert written == (["hi"] if allow else [])


@pytest.mark.parametrize("origin", [None, "https://evil.example", "http://127.0.0.1:9999"])
def test_other_origins_are_rejected(origin):
    client = make_client([reply("should never run")])
    headers = {"origin": origin} if origin else {}
    with pytest.raises(WebSocketDisconnect) as err:
        with client.websocket_connect("/ws", headers=headers) as ws:
            ws.receive_json()
    assert err.value.code == 1008


def test_second_request_while_busy_is_refused():
    import threading

    gate = threading.Event()

    class SlowBrain:
        def chat(self, messages, tools):
            gate.wait(5)
            return reply("finally")

    def factory(confirm, on_event):
        return Agent(SlowBrain(), confirm=confirm, on_event=on_event)

    client = TestClient(create_app(agent_factory=factory, port=8765))
    with client.websocket_connect("/ws", headers=ORIGIN) as ws:
        ws.send_json({"type": "ask", "text": "one"})
        receive_until(ws, "status")
        ws.send_json({"type": "ask", "text": "two"})
        error, _ = receive_until(ws, "error")
        assert "Still working" in error["text"]
        gate.set()
        answer, _ = receive_until(ws, "answer")
        assert answer["text"] == "finally"


def test_main_web_flag_starts_dashboard(monkeypatch):
    import sys

    from loki import main as main_mod
    from loki import server

    started = []
    monkeypatch.setattr(server, "serve", lambda port: started.append(port))
    monkeypatch.setattr(sys, "argv", ["loki", "--web"])
    main_mod.main()
    assert started == [main_mod.settings.web_port]
