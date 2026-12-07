"""Central settings for LOKI.

Everything is read from environment variables so you can change behaviour
without editing code (12-factor style). Copy `.env.example` to `.env`; it is
loaded automatically. Variables already set in your shell take priority.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env reader (no extra dependency). Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


load_dotenv()


def _paths(env_var: str, default: list[str]) -> list[Path]:
    raw = os.getenv(env_var)
    items = raw.split(":") if raw else default
    return [Path(p).expanduser().resolve() for p in items if p]


@dataclass
class Settings:
    # The "brain": any Ollama model that supports tool calling.
    model: str = field(default_factory=lambda: os.getenv("LOKI_MODEL", "qwen2.5:3b"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    # How long Ollama keeps the model in RAM after a reply ("2m", "30s", "0" = unload immediately).
    keep_alive: str = field(default_factory=lambda: os.getenv("LOKI_KEEP_ALIVE", "2m"))

    # Which brain to use: "ollama" (local, free, default), "claude" or "openai".
    brain: str = field(default_factory=lambda: os.getenv("LOKI_BRAIN", "ollama").strip().lower())
    claude_model: str = field(default_factory=lambda: os.getenv("LOKI_CLAUDE_MODEL", "claude-haiku-5-5"))
    openai_model: str = field(default_factory=lambda: os.getenv("LOKI_OPENAI_MODEL", "gpt-4.1-mini"))

    # Sandbox: LOKI may only touch files inside these folders.
    allowed_dirs: list[Path] = field(
        default_factory=lambda: _paths("LOKI_ALLOWED_DIRS", ["~/Documents", "~/Desktop", "~/Downloads"])
    )

    # Voice
    voice: str = field(default_factory=lambda: os.getenv("LOKI_VOICE", "Daniel"))  # macOS `say -v ?` lists voices
    whisper_model: str = field(default_factory=lambda: os.getenv("LOKI_WHISPER_MODEL", "base.en"))
    wake_word: str = field(default_factory=lambda: os.getenv("LOKI_WAKE_WORD", "loki"))
    whisper_device: str = field(default_factory=lambda: os.getenv("LOKI_WHISPER_DEVICE", "cpu"))  # "mps" = Apple GPU (experimental)

    # Browser used by open_url when none is named ("" = system default browser)
    browser: str = field(default_factory=lambda: os.getenv("LOKI_BROWSER", ""))

    # Where Google sign-in files live. Outside the repo so they can never be pushed to GitHub.
    google_dir: Path = field(
        default_factory=lambda: Path(os.getenv("LOKI_GOOGLE_DIR", "~/.config/loki")).expanduser()
    )

    # Long-term memory (Phase 4)
    memory_path: Path = field(
        default_factory=lambda: Path(os.getenv("LOKI_MEMORY_PATH", "~/.config/loki/memory.db")).expanduser()
    )
    embed_model: str = field(default_factory=lambda: os.getenv("LOKI_EMBED_MODEL", "nomic-embed-text"))

    # Web dashboard (Phase 6). Bound to this computer only.
    web_port: int = field(default_factory=lambda: int(os.getenv("LOKI_WEB_PORT", "8765")))

    # Agent loop guard: max think->act cycles per request.
    max_steps: int = field(default_factory=lambda: int(os.getenv("LOKI_MAX_STEPS", "8")))


settings = Settings()
