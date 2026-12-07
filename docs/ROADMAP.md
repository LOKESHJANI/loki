# LOKI Roadmap

Each phase is its own commit or PR, so the Git history shows the project growing.

| Phase | Feature | What you learn |
|---|---|---|
| ✅ 1 | Core agent loop, file and system tools, sandbox, confirmations, push-to-talk voice | LLM tool calling, ReAct, adapters, testing with fakes |
| ✅ 2 | **Web**: search the web, read pages; untrusted-content markers, SSRF guard, context-window trimming | Web scraping, prompt injection, SSRF, context management |
| ✅ 3 | **Gmail**: search, read, draft; send only after typed confirmation (Calendar later) | OAuth 2.0, Google APIs, least-privilege scopes |
| ✅ 4 | **Memory**: remembers facts you ask it to (SQLite + embeddings), auto-recalled each turn | RAG, vector search, embeddings |
| ✅ 5 | **Wake word** "Hey LOKI" (Whisper-based, sound-key matching), hands-free mode | Always-on audio, VAD, phonetic matching, wake-word trade-offs |
| ✅ 6 | **Web dashboard**: chat UI, live tool log, approve/deny buttons (FastAPI + WebSocket) | Async Python, WebSockets, threading, CSWSH defence |
| ✅ 7 | **Pluggable brains**: Ollama, Claude or OpenAI via `LOKI_BRAIN` | Provider abstraction, tool-calling formats, cost/privacy/quality trade-offs |
| 9 | **Browser automation** (Playwright) for sites that allow it, with confirmation before any submit | Headless browsers, DOM, ToS-aware automation |
| 8 | **Audit log and evals**: every action logged; a test set of tasks scored automatically | Observability, LLM evaluation |
