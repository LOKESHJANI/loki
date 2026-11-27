"""Sign in with Google (OAuth 2.0) for the Gmail tools.

How it works:
1. You create an "OAuth client" in Google Cloud and download credentials.json.
   That file identifies the *app* (LOKI), not you.
2. `python -m loki.google_auth` opens Google's own sign-in page in your browser.
   You choose an account and approve the listed permissions ("scopes").
   LOKI never sees your password.
3. Google gives back a token, saved as token.json. LOKI uses it for API calls
   and refreshes it automatically when it expires.

Least privilege: we ask only for what the tools need.
- gmail.readonly: search and read mail (cannot delete or change anything)
- gmail.compose:  create drafts and send mail
"""
from __future__ import annotations

from pathlib import Path

from .config import settings

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]


class GoogleNotConnected(Exception):
    """Raised when Gmail hasn't been set up yet."""


def credentials_path() -> Path:
    return settings.google_dir / "credentials.json"


def token_path() -> Path:
    return settings.google_dir / "token.json"


def load_credentials():
    """Return valid credentials, refreshing them if needed. Never opens a browser."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if not token_path().is_file():
        raise GoogleNotConnected("Gmail isn't connected yet. Run: python -m loki.google_auth")
    creds = Credentials.from_authorized_user_file(str(token_path()), SCOPES)
    if not creds.valid:
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _save(creds)
        else:
            raise GoogleNotConnected("Gmail sign-in expired. Run: python -m loki.google_auth")
    return creds


def _save(creds) -> None:
    settings.google_dir.mkdir(parents=True, exist_ok=True)
    token_path().write_text(creds.to_json())
    token_path().chmod(0o600)  # readable only by you


def login() -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    if not credentials_path().is_file():
        raise SystemExit(
            f"Missing {credentials_path()}\n"
            "Download your OAuth client file from Google Cloud and save it there.\n"
            "See docs/SETUP_GMAIL.md."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path()), SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent")
    _save(creds)
    print(f"Gmail connected. Token saved to {token_path()}")


if __name__ == "__main__":
    login()
