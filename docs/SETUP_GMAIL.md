# Connecting LOKI to Gmail

About 10 minutes, once. Free. You need a Google account and a browser.

Google moves its console menus around now and then. If a name below doesn't match exactly, look for the closest equivalent.

## 1. Create a Google Cloud project
1. Go to <https://console.cloud.google.com/> and sign in with the Gmail account LOKI should use.
2. Click the project picker at the top → **New project** → name it `loki` → **Create**. Make sure it's selected.

## 2. Turn on the Gmail API
1. Go to **APIs & Services → Library**.
2. Search for **Gmail API** → open it → **Enable**.

## 3. Set up the consent screen
1. Go to **Google Auth Platform** (also reachable via **APIs & Services → OAuth consent screen**) → **Get started**.
2. App name: `LOKI`. User support email: your email. → **Next**.
3. Audience: **External** → **Next**.
4. Contact email: your email → **Next** → agree → **Create**.
5. Open **Audience** → under **Test users** click **Add users** → add your own Gmail address → **Save**.
   Only test users can sign in, which is exactly what you want for a personal assistant.

## 4. Create the desktop client
1. Open **Clients** → **Create client**.
2. Application type: **Desktop app**. Name: `LOKI desktop`. → **Create**.
3. Click **Download JSON**.

## 5. Put the file where LOKI looks for it
In the terminal:
```bash
mkdir -p ~/.config/loki
mv ~/Downloads/client_secret_*.json ~/.config/loki/credentials.json
```
This folder is outside the project, so the file can never be pushed to GitHub.

## 6. Sign in
```bash
source .venv/bin/activate
python -m loki.google_auth
```
Your browser opens Google's sign-in page.
- Pick your account.
- You'll see **"Google hasn't verified this app"**. That's expected for your own unpublished app: click **Continue**.
- Approve the two permissions: read your email, and compose/send email.

The terminal prints `Gmail connected.`

## 7. Try it
```bash
python -m loki
```
- "Do I have any unread emails?"
- "Any emails from StFX this week?"
- "Draft an email to name@example.com saying I'll be there at 3." The draft appears in Gmail's **Drafts** folder.
- "Send an email to name@example.com saying thanks." LOKI shows the exact To, Subject and Body and waits for you to type `y`.

## Troubleshooting
| Problem | Fix |
|---|---|
| `Missing ~/.config/loki/credentials.json` | Redo step 5; check the file name. |
| `Access blocked: LOKI has not completed the Google verification process` | Your address isn't a test user. Redo step 3.5. |
| Sign-in expired after about a week | Apps in "Testing" mode get 7-day sign-ins. Run `python -m loki.google_auth` again. |
| Want to disconnect | Delete `~/.config/loki/token.json`, and remove LOKI at <https://myaccount.google.com/permissions>. |
