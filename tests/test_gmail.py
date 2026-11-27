"""Gmail tool tests with a fake Gmail service: no Google account or network needed."""
import base64
import email
import email.message

import pytest

from loki import google_auth
from loki.agent import Agent
from loki.tools import gmail
from loki.tools.web import UNTRUSTED_START


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode()


class Call:
    """Mimics the googleapiclient pattern: service.users().messages().list(...).execute()."""

    def __init__(self, result, log, name, kwargs):
        self.result, self.log, self.name, self.kwargs = result, log, name, kwargs

    def execute(self):
        self.log.append((self.name, self.kwargs))
        return self.result(self.kwargs) if callable(self.result) else self.result


class FakeGmail:
    def __init__(self, messages):
        self.messages_by_id = messages
        self.log = []

    def users(self):
        return self

    def messages(self):
        fake = self

        class Messages:
            def list(self, **kw):
                ids = [{"id": i} for i in fake.messages_by_id][: kw["maxResults"]]
                return Call({"messages": ids} if ids else {}, fake.log, "list", kw)

            def get(self, **kw):
                return Call(fake.messages_by_id[kw["id"]], fake.log, "get", kw)

            def send(self, **kw):
                return Call({"id": "sent1"}, fake.log, "send", kw)

        return Messages()

    def drafts(self):
        fake = self

        class Drafts:
            def create(self, **kw):
                return Call({"id": "draft1"}, fake.log, "draft", kw)

        return Drafts()


INBOX = {
    "m1": {
        "snippet": "We'd like to invite you to an interview",
        "payload": {
            "mimeType": "multipart/alternative",
            "headers": [
                {"name": "From", "value": "Recruiter <hr@example.com>"},
                {"name": "To", "value": "me@example.com"},
                {"name": "Subject", "value": "Interview invitation"},
                {"name": "Date", "value": "Fri, 27 Nov 2026 10:00:00 -0400"},
            ],
            "parts": [
                {"mimeType": "text/html", "body": {"data": b64("<p>html</p>")}},
                {"mimeType": "text/plain", "body": {"data": b64("Hi! Are you free Tuesday at 2pm?")}},
            ],
        },
    }
}


@pytest.fixture
def fake(monkeypatch):
    service = FakeGmail(INBOX)
    monkeypatch.setattr(gmail, "get_service", lambda: service)
    return service


def decoded(raw: str) -> email.message.Message:
    return email.message_from_bytes(base64.urlsafe_b64decode(raw))


def test_search_lists_sender_subject_and_id(fake):
    out = gmail.search_emails("newer_than:7d")
    assert out.startswith(UNTRUSTED_START)
    assert "id=m1" in out and "Recruiter <hr@example.com>" in out and "Interview invitation" in out
    assert fake.log[0] == ("list", {"userId": "me", "q": "newer_than:7d", "maxResults": 5})


def test_search_with_no_results(monkeypatch):
    monkeypatch.setattr(gmail, "get_service", lambda: FakeGmail({}))
    assert gmail.search_emails("from:nobody") == "No emails match 'from:nobody'."


def test_read_email_prefers_plain_text_part(fake):
    out = gmail.read_email("m1")
    assert "Are you free Tuesday at 2pm?" in out
    assert "<p>html</p>" not in out
    assert out.startswith(UNTRUSTED_START)


def test_create_draft_builds_a_real_email(fake):
    out = gmail.create_draft("friend@gmail.com", "Hello", "Hi, how are you doing?")
    assert "NOT been sent" in out
    name, kwargs = fake.log[-1]
    assert name == "draft"
    msg = decoded(kwargs["body"]["message"]["raw"])
    assert msg["To"] == "friend@gmail.com" and msg["Subject"] == "Hello"
    assert "how are you doing" in msg.get_payload()


@pytest.mark.parametrize("bad", ["Bharat Gopal Sami", "bharath at gmail dot com", "a@b", ""])
def test_invalid_addresses_are_rejected_not_guessed(fake, bad):
    assert "not a valid email address" in gmail.create_draft(bad, "s", "b")
    assert "not a valid email address" in gmail.send_email(bad, "s", "b")
    assert fake.log == []  # nothing reached Gmail


def test_send_email_is_dangerous_and_blocked_without_yes(fake):
    from loki.tools import REGISTRY

    assert REGISTRY["send_email"].dangerous is True
    assert REGISTRY["create_draft"].dangerous is False

    class Brain:
        replies = [
            {"content": "", "tool_calls": [{"name": "send_email", "arguments": {"to": "x@y.com", "subject": "s", "body": "b"}}]},
            {"content": "Okay, not sent.", "tool_calls": []},
        ]

        def chat(self, messages, tools):
            return self.replies.pop(0)

    Agent(Brain(), confirm=lambda *_: False).ask("send it")
    assert not any(name == "send" for name, _ in fake.log)


def test_not_connected_gives_setup_instructions(monkeypatch):
    def missing():
        raise google_auth.GoogleNotConnected("Gmail isn't connected yet. Run: python -m loki.google_auth")

    monkeypatch.setattr(gmail, "get_service", missing)
    assert "python -m loki.google_auth" in gmail.search_emails("x")


def test_token_missing_raises_not_connected(tmp_path, monkeypatch):
    monkeypatch.setattr(google_auth.settings, "google_dir", tmp_path)
    with pytest.raises(google_auth.GoogleNotConnected):
        google_auth.load_credentials()


def test_clean_text_removes_entities_and_invisible_padding():
    raw = "It&#39;s time to activate ͏ ͏ ͏ ​ your account"
    assert gmail.clean_text(raw) == "It's time to activate your account"
