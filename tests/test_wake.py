import pytest

from loki.voice.wake import match_wake


@pytest.mark.parametrize(
    "heard, command",
    [
        ("Hey LOKI", ""),
        ("Hey, Loki.", ""),
        ("loki", ""),
        ("Okay Loki, what time is it?", "what time is it"),
        ("Hey Lokey open Safari", "open Safari"),
        ("Hey low key, check my email", "check my email"),
        ("Hello Loky. Who is the Chief Minister of Tamil Nadu?", "Who is the Chief Minister of Tamil Nadu"),
    ],
)
def test_wakes_on_common_transcriptions(heard, command):
    assert match_wake(heard) == (True, command)


@pytest.mark.parametrize(
    "heard",
    [
        "",
        "Hey",
        "I'm feeling lucky today",
        "Look at this",
        "Can you pass the salt",
        "Hey look over there",
        "The movie Loki was great",  # wake word must come first, not mid-sentence
    ],
)
def test_ignores_other_speech(heard):
    assert match_wake(heard) == (False, "")


def test_custom_wake_word():
    assert match_wake("Hey Jarvis, lights on", wake_word="jarvis") == (True, "lights on")
    assert match_wake("Hey Loki", wake_word="jarvis") == (False, "")
