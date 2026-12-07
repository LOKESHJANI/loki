"""Web dashboard server.

    python -m loki --web   ->  http://127.0.0.1:8765

One WebSocket per browser tab carries everything as small JSON messages:

    browser -> server   {"type": "ask", "text": "..."}
                        {"type": "approve", "id": "...", "allow": true}
                        {"type": "reset"}
    server -> browser   {"type": "status", "busy": true}
                        {"type": "event", "kind": "tool" | "result" | "memory", "text": "..."}
                        {"type": "confirm", "id": "...", "tool": "send_email", "args": {...}}
                        {"type": "answer", "text": "...", "secs": 1.4}
                        {"type": "error", "text": "..."}

The agent is synchronous (it blocks while the model thinks), so each request
runs in a worker thread. When the agent needs approval, that thread sends a
"confirm" message and waits; the WebSocket reader keeps running and wakes it
when the "approve" message arrives.

Security: the server listens on 127.0.0.1 only, and rejects WebSocket
connections whose Origin isn't this dashboard. Without that check, any website
you visit could open ws://127.0.0.1:8765 from your browser and give LOKI
orders (cross-site WebSocket hijacking).
"""
from __future__ import annotations

import asyncio
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .agent import Agent

PAGE = Path(__file__).parent / "web" / "index.html"
APPROVAL_TIMEOUT = 300  # seconds; no answer counts as "deny"

AgentFactory = Callable[..., Agent]  # called with confirm=..., on_event=...


def default_agent_factory(confirm, on_event) -> Agent:
    from .brain import make_brain
    from .config import settings
    from .tools.remember import get_memory

    return Agent(
        brain=make_brain(settings),
        confirm=confirm,
        max_steps=settings.max_steps,
        on_event=on_event,
        memory=get_memory(),
    )


def allowed_origins(port: int) -> set[str]:
    return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}


def create_app(agent_factory: AgentFactory = default_agent_factory, port: int = 8765) -> FastAPI:
    app = FastAPI(title="LOKI dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    origins = allowed_origins(port)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if ws.headers.get("origin") not in origins:
            await ws.close(code=1008)  # policy violation
            return
        await ws.accept()

        loop = asyncio.get_running_loop()
        pending: dict[str, dict] = {}  # approval id -> {"event": Event, "allow": bool}
        busy = False

        def send_from_thread(message: dict) -> None:
            asyncio.run_coroutine_threadsafe(ws.send_json(message), loop).result(timeout=10)

        def on_event(kind: str, text: str) -> None:
            send_from_thread({"type": "event", "kind": kind, "text": text})

        def confirm(name: str, args: dict) -> bool:
            approval_id = uuid.uuid4().hex
            entry = {"event": threading.Event(), "allow": False}
            pending[approval_id] = entry
            send_from_thread({"type": "confirm", "id": approval_id, "tool": name, "args": args})
            answered = entry["event"].wait(timeout=APPROVAL_TIMEOUT)
            pending.pop(approval_id, None)
            return answered and entry["allow"]

        agent = agent_factory(confirm=confirm, on_event=on_event)

        async def run(text: str) -> None:
            nonlocal busy
            started = time.perf_counter()
            try:
                answer = await asyncio.to_thread(agent.ask, text)
                await ws.send_json({"type": "answer", "text": answer, "secs": round(time.perf_counter() - started, 1)})
            except Exception as e:  # e.g. Ollama not running
                await ws.send_json({"type": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                busy = False
                await ws.send_json({"type": "status", "busy": False})

        try:
            while True:
                msg = await ws.receive_json()
                kind = msg.get("type")
                if kind == "ask":
                    text = str(msg.get("text", "")).strip()
                    if not text:
                        continue
                    if busy:
                        await ws.send_json({"type": "error", "text": "Still working on the last request."})
                        continue
                    busy = True
                    await ws.send_json({"type": "status", "busy": True})
                    asyncio.create_task(run(text))
                elif kind == "approve":
                    entry = pending.get(str(msg.get("id")))
                    if entry:
                        entry["allow"] = msg.get("allow") is True
                        entry["event"].set()
                elif kind == "reset" and not busy:
                    agent.reset()
        except WebSocketDisconnect:
            pass
        finally:
            for entry in pending.values():  # tab closed: deny anything still waiting
                entry["event"].set()

    return app


def serve(port: int, open_browser: bool = True) -> None:
    import webbrowser

    import uvicorn

    from .brain import BrainConfigError, describe_brain, make_brain
    from .config import settings

    try:
        make_brain(settings)  # fail fast on a missing API key, before opening the browser
    except BrainConfigError as e:
        raise SystemExit(str(e))
    url = f"http://127.0.0.1:{port}"
    print(f"LOKI dashboard: {url}  (Ctrl+C to stop). Brain: {describe_brain(settings)}")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    uvicorn.run(create_app(port=port), host="127.0.0.1", port=port, log_level="warning")
