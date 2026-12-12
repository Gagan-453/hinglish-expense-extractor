"""WhatsApp front door: the official WhatsApp Cloud API (Meta), via a webhook.

How it works:
  1. You message the bot's WhatsApp number.
  2. Meta POSTs the message as JSON to our webhook URL (this server, reached through a tunnel).
  3. We check the request really came from Meta (HMAC signature with the app secret), answer 200
     at once, and process the message in the background.
  4. We reply by POSTing to Meta's Graph API with our access token.

Meta first checks the URL with a GET (hub.verify_token must match ours; we echo hub.challenge).
Meta can deliver the same message twice, so message ids are remembered and duplicates ignored.
Only phone numbers in WHATSAPP_ALLOWED are served.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import threading
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import IST, Bot


def valid_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    if not header or not header.startswith("sha256="):
        return False
    want = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(want, header.removeprefix("sha256="))


def text_messages(payload: dict) -> list[tuple[str, str, str, int]]:
    """(message id, sender phone, text, unix time) for every text message in a webhook payload."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []) or []:
                if m.get("type") == "text":
                    out.append((m["id"], m["from"], m["text"]["body"], int(m["timestamp"])))
    return out


class WhatsApp:
    def __init__(self, token: str, phone_number_id: str, verify_token: str, app_secret: str,
                 allowed: set[str], bot: Bot, graph_version: str = "v27.0"):
        self.token, self.phone_id, self.verify_token = token, phone_number_id, verify_token
        self.app_secret, self.allowed, self.bot, self.version = app_secret, allowed, bot, graph_version
        self.seen: deque[str] = deque(maxlen=1000)
        self.lock = threading.Lock()

    def send(self, to: str, text: str) -> None:
        body = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text[:4000]}}
        req = urllib.request.Request(f"https://graph.facebook.com/{self.version}/{self.phone_id}/messages",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.token}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()

    def process(self, payload: dict) -> None:
        for mid, sender, text, ts in text_messages(payload):
            with self.lock:
                if mid in self.seen:
                    continue
                self.seen.append(mid)
            if sender not in self.allowed:
                continue                     # stay silent to strangers
            reply = self.bot.handle(f"whatsapp:{sender}", text, dt.datetime.fromtimestamp(ts, IST))
            try:
                self.send(sender, reply)
            except Exception as e:
                print("send failed:", e)

    def handler(self):
        wa = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                if q.get("hub.mode") == ["subscribe"] and q.get("hub.verify_token") == [wa.verify_token]:
                    self._reply(200, q.get("hub.challenge", [""])[0])
                else:
                    self._reply(403, "forbidden")

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if not valid_signature(body, self.headers.get("X-Hub-Signature-256"), wa.app_secret):
                    self._reply(401, "bad signature")
                    return
                self._reply(200, "ok")       # answer Meta at once; the model can take a second
                threading.Thread(target=wa.process, args=(json.loads(body),), daemon=True).start()

            def _reply(self, code: int, text: str):
                self.send_response(code)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *args):    # don't print phone numbers / paths to the console
                pass

        return Handler

    def run(self, port: int = 8080) -> None:
        print(f"WhatsApp webhook listening on http://127.0.0.1:{port}/ (expose it with a tunnel)")
        ThreadingHTTPServer(("127.0.0.1", port), self.handler()).serve_forever()
