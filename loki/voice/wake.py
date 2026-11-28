"""Wake-word matching: did this transcript start with "LOKI"?

Speech recognition rarely spells a name the same way twice. "Hey LOKI" may
come back as "Hey, Loki.", "hey lokey", "Low key" or "Hello, Loki". So we:
1. normalise the text (lowercase, no punctuation),
2. skip greetings like "hey" / "okay",
3. compare the next word (or next two words joined) to the wake word by a
   rough *sound key*, so different spellings of the same sound match.

Plain spelling similarity is a poor fit: "look" and "lock" are as close to
"loki" as "loky" is, while "lokey" and "low key" are further away. Turning
words into sound keys ("lowkey" -> "loki", "lokey" -> "loki") fixes that.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

GREETINGS = {"hey", "hi", "hello", "ok", "okay", "yo", "oi", "a", "hay"}
MIN_RATIO = 0.9  # near-exact sound-key match for anything the rules miss


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def sound_key(word: str) -> str:
    """Very small phonetic normaliser, enough for short names."""
    w = re.sub(r"[^a-z]", "", word.lower())
    w = w.replace("ck", "k").replace("c", "k").replace("ow", "o").replace("oa", "o")
    w = re.sub(r"(ey|ie|ee|y)$", "i", w)
    return w


def _similar(a: str, b: str) -> float:
    ka, kb = sound_key(a), sound_key(b)
    return 1.0 if ka == kb else SequenceMatcher(None, ka, kb).ratio()


def match_wake(transcript: str, wake_word: str = "loki") -> tuple[bool, str]:
    """Return (woke, command). `command` is whatever was said after the wake word,
    so "Hey LOKI, what time is it?" both wakes LOKI and asks the question."""
    wake = wake_word.lower()
    words = _words(transcript)
    i = 0
    while i < len(words) and i < 2 and words[i] in GREETINGS:
        i += 1
    if i >= len(words):
        return False, ""
    if _similar(words[i], wake) >= MIN_RATIO:
        rest = words[i + 1 :]
    elif i + 1 < len(words) and _similar(words[i] + words[i + 1], wake) >= MIN_RATIO:  # "low key"
        rest = words[i + 2 :]
    else:
        return False, ""
    # Keep the original wording/punctuation of the command part.
    return True, _tail(transcript, len(words) - len(rest))


def _tail(transcript: str, skip_words: int) -> str:
    """Drop the first `skip_words` words from the original text, keeping the rest as spoken."""
    matches = list(re.finditer(r"[A-Za-z0-9']+", transcript))
    if skip_words >= len(matches):
        return ""
    return transcript[matches[skip_words].start() :].strip(" ,.!?")
