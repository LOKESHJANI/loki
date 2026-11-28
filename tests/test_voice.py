import numpy as np

from loki.voice.listen import resample


def test_resample_48k_to_16k_keeps_duration_and_shape():
    rate = 48_000
    t = np.arange(rate) / rate  # 1 second
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = resample(tone, rate)
    assert out.dtype == np.float32
    assert out.size == 16_000
    assert abs(float(np.max(out)) - 1.0) < 0.05


def test_resample_noop_at_16k():
    audio = np.zeros(1600, dtype=np.float32)
    assert resample(audio, 16_000).size == 1600


def test_record_collects_until_silence_without_reopening_mic():
    from loki.voice.listen import Listener

    lis = Listener.__new__(Listener)  # skip loading Whisper
    import queue

    lis._queue, lis._recording, lis.threshold, lis.rate = queue.Queue(), False, 0.01, 16_000
    lis._stream = object()  # pretend the mic is already open
    loud, quiet = np.full(1600, 0.5, np.float32), np.zeros(1600, np.float32)
    import threading
    import time

    def mic():  # feed audio like a real mic would, once recording starts
        while not lis._recording:
            time.sleep(0.001)
        for block in [loud] * 5 + [quiet] * 20:
            lis._queue.put(block)

    threading.Thread(target=mic, daemon=True).start()
    audio = lis.record(silence_secs=1.2)
    assert audio.size == 1600 * (5 + 12)  # stops after 1.2 s of quiet
    assert lis._recording is False


def _listener_with(blocks, rate=16_000):
    """A Listener with a fake open mic that plays `blocks` once recording starts."""
    import queue
    import threading
    import time

    from loki.voice.listen import Listener

    lis = Listener.__new__(Listener)
    lis._queue, lis._recording, lis.threshold, lis.rate = queue.Queue(), False, 0.01, rate
    lis._stream, lis.hotwords = object(), "LOKI"

    def mic():
        while not lis._recording:
            time.sleep(0.001)
        for block in blocks:
            lis._queue.put(block)

    threading.Thread(target=mic, daemon=True).start()
    return lis


def test_waiting_for_speech_keeps_only_a_short_preroll():
    quiet, loud = np.zeros(1600, np.float32), np.full(1600, 0.5, np.float32)
    lis = _listener_with([quiet] * 300 + [loud] * 3 + [quiet] * 10)  # 30 s of silence first
    audio = lis.record(silence_secs=0.8, max_wait=None)
    assert audio.size == 1600 * (2 + 3 + 8)  # 2 quiet pre-roll blocks, speech, trailing quiet


def test_max_wait_gives_up_quietly():
    lis = _listener_with([np.zeros(1600, np.float32)] * 30)
    assert lis.record(max_wait=1.0).size == 0


def test_listen_for_wake_ignores_other_speech(monkeypatch):
    from loki.voice.listen import Listener

    heard = iter(["Can you pass the salt", "I'm feeling lucky", "Hey LOKI, what time is it?"])
    lis = Listener.__new__(Listener)
    monkeypatch.setattr(lis, "record", lambda **kw: np.ones(10, np.float32), raising=False)
    monkeypatch.setattr(lis, "transcribe", lambda audio: next(heard), raising=False)
    assert Listener.listen_for_wake(lis) == "what time is it"


class FakeSpeaker:
    def __init__(self):
        self.chimes = 0

    def chime(self):
        self.chimes += 1


class FakeListener:
    def __init__(self, wake_command, follow_up=""):
        self.wake_command, self.follow_up = wake_command, follow_up

    def listen_for_wake(self, wake_word):
        return self.wake_command

    def listen(self):
        return self.follow_up


def test_wake_turn_uses_command_from_same_breath():
    from loki.main import wake_turn

    speaker = FakeSpeaker()
    assert wake_turn(FakeListener("what time is it"), speaker) == "what time is it"
    assert speaker.chimes == 0


def test_wake_turn_chimes_then_listens():
    from loki.main import wake_turn

    speaker = FakeSpeaker()
    assert wake_turn(FakeListener("", follow_up="open Safari"), speaker) == "open Safari"
    assert speaker.chimes == 1
