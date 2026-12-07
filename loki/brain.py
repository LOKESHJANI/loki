"""The "brain": a thin adapter around the LLM.

The rest of LOKI only knows about the `Brain` protocol below, so switching
from Ollama to Claude or OpenAI later means writing one new class - nothing
else changes. (This is the Adapter pattern; a good interview talking point.)

Every brain returns the same normalized shape:
    {"content": "text reply", "tool_calls": [{"name": "...", "arguments": {...}}]}
"""
from __future__ import annotations

import json
import re
from typing import Protocol


class Brain(Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> dict: ...


def extract_text_tool_calls(content: str, known_tools: set[str]) -> list[dict]:
    """Fallback for small local models that *write* a tool call as text
    instead of using the structured tool_calls field, e.g.

        <tool_call>{"name": "get_datetime", "arguments": {}}</tool_call>
        {"name": "read_file", "arguments": {"path": "~/x.txt"}}

    Only calls to tools we actually have are accepted.
    """
    calls = []
    candidates = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.S)
    if not candidates:
        candidates = re.findall(r"\{[^{}]*\"name\"[^{}]*(?:\{[^{}]*\}[^{}]*)?\}", content, re.S)
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", obj.get("parameters", {})) or {}
        if name in known_tools and isinstance(args, dict):
            calls.append({"name": name, "arguments": args})
    return calls


class OllamaBrain:
    """Talks to a local Ollama server (https://ollama.com)."""

    def __init__(
        self, model: str, host: str, temperature: float = 0.0, keep_alive: str = "2m", num_ctx: int = 8192,
        timeout: float = 120.0,
    ):
        import ollama  # imported lazily so tests don't need it

        self.model = model
        # Without a timeout, a stuck model call would hang LOKI forever.
        self.client = ollama.Client(host=host, timeout=timeout)
        # Temperature 0 = most predictable output, which makes tool use reliable.
        # num_ctx = context window in tokens. Ollama's default is small; web pages need more.
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        # Unload the model from RAM this long after the last reply (matters on 8 GB Macs).
        self.keep_alive = keep_alive

    @staticmethod
    def to_ollama(messages: list[dict]) -> list[dict]:
        """Ollama's message format has no tool-call ids, so strip them."""
        out = []
        for m in messages:
            m = {k: v for k, v in m.items() if k != "tool_call_id"}
            if m.get("tool_calls"):
                m["tool_calls"] = [{"function": c["function"]} for c in m["tool_calls"]]
            out.append(m)
        return out

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        messages = self.to_ollama(messages)
        response = self.client.chat(
            model=self.model, messages=messages, tools=tools, options=self.options, keep_alive=self.keep_alive
        )
        msg = response.message
        content = msg.content or ""
        calls = [
            {"name": c.function.name, "arguments": dict(c.function.arguments or {})}
            for c in (msg.tool_calls or [])
        ]
        if not calls and content:
            known = {t["function"]["name"] for t in tools}
            calls = extract_text_tool_calls(content, known)
            if calls:
                content = ""  # it was a tool call, not an answer
        return {"content": content, "tool_calls": calls}


class ClaudeBrain:
    """Anthropic's Claude via its official SDK. Needs ANTHROPIC_API_KEY.

    Claude's format differs from Ollama's:
    - the system prompt is a separate parameter, not a message;
    - a tool call is a "tool_use" content block with an id;
    - tool results go back in a *user* message as "tool_result" blocks, and
      several results in a row must share one message.
    """

    def __init__(self, model: str, max_tokens: int = 1024, timeout: float = 120.0, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=timeout)  # reads ANTHROPIC_API_KEY
        self.client = client
        self.model = model
        self.max_tokens = max_tokens

    @staticmethod
    def to_claude(messages: list[dict]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                continue
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                for c in m.get("tool_calls") or []:
                    blocks.append(
                        {"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": c["function"]["arguments"]}
                    )
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no reply)"}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)  # merge consecutive results
                else:
                    out.append({"role": "user", "content": [block]})
        return system, out

    @staticmethod
    def to_claude_tools(tools: list[dict]) -> list[dict]:
        return [
            {"name": t["function"]["name"], "description": t["function"]["description"], "input_schema": t["function"]["parameters"]}
            for t in tools
        ]

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        system, msgs = self.to_claude(messages)
        response = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=msgs, tools=self.to_claude_tools(tools)
        )
        text, calls = [], []
        for block in response.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "tool_use":
                calls.append({"id": block.id, "name": block.name, "arguments": dict(block.input or {})})
        return {"content": "".join(text), "tool_calls": calls}


class OpenAIBrain:
    """OpenAI's Chat Completions API. Needs OPENAI_API_KEY.

    Closest to Ollama's format, except tool calls carry ids and their
    arguments travel as a JSON *string*, which we parse back into a dict.
    """

    def __init__(self, model: str, timeout: float = 120.0, client=None):
        if client is None:
            import openai

            client = openai.OpenAI(timeout=timeout)  # reads OPENAI_API_KEY
        self.client = client
        self.model = model

    @staticmethod
    def to_openai(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append(
                    {
                        "role": "assistant",
                        "content": m.get("content") or None,
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])},
                            }
                            for c in m["tool_calls"]
                        ],
                    }
                )
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        response = self.client.chat.completions.create(
            model=self.model, messages=self.to_openai(messages), tools=tools or None
        )
        msg = response.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": c.id, "name": c.function.name, "arguments": args if isinstance(args, dict) else {}})
        return {"content": msg.content or "", "tool_calls": calls}


class BrainConfigError(Exception):
    """The chosen brain can't start (unknown name or missing API key)."""


CLOUD_KEYS = {"claude": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def describe_brain(settings) -> str:
    return {
        "ollama": f"Ollama {settings.model} (local)",
        "claude": f"Claude {settings.claude_model} (cloud)",
        "openai": f"OpenAI {settings.openai_model} (cloud)",
    }.get(settings.brain, settings.brain)


def make_brain(settings) -> Brain:
    """Factory: build the brain named by LOKI_BRAIN. Nothing else in LOKI changes."""
    import os

    if settings.brain in CLOUD_KEYS and not os.getenv(CLOUD_KEYS[settings.brain]):
        raise BrainConfigError(
            f"LOKI_BRAIN={settings.brain} needs {CLOUD_KEYS[settings.brain]} in your .env file."
        )
    if settings.brain == "ollama":
        return OllamaBrain(settings.model, settings.ollama_host, keep_alive=settings.keep_alive)
    if settings.brain == "claude":
        return ClaudeBrain(settings.claude_model)
    if settings.brain == "openai":
        return OpenAIBrain(settings.openai_model)
    raise BrainConfigError(f"Unknown LOKI_BRAIN '{settings.brain}'. Use ollama, claude or openai.")
