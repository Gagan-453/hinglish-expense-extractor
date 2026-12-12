"""Telegram front door: long polling, so no public URL is needed.

The bot asks Telegram "anything new?" in a loop (getUpdates with a 30 s wait) and answers with
sendMessage. Only chat ids in TELEGRAM_ALLOWED are served; anyone else is told their id, so you
can add yourself, and nothing else.
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.error
import urllib.request

from .core import IST, Bot

API = "https://api.telegram.org/bot{token}/{method}"


class Telegram:
    def __init__(self, token: str, allowed: set[str], bot: Bot):
        self.token, self.allowed, self.bot = token, allowed, bot

    def call(self, method: str, **params) -> dict:
        req = urllib.request.Request(API.format(token=self.token, method=method),
                                     data=json.dumps(params).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=40) as r:
            return json.load(r)

    def reply_to(self, update: dict) -> tuple[str, str] | None:
        """(chat_id, reply) for a text message, else None."""
        msg = update.get("message") or update.get("edited_message")
        if not msg or "text" not in msg:
            return None
        chat = str(msg["chat"]["id"])
        if chat not in self.allowed:
            return chat, f"This is a private bot. Your chat id is {chat}; add it to TELEGRAM_ALLOWED to use it."
        when = dt.datetime.fromtimestamp(msg["date"], IST)
        return chat, self.bot.handle(f"telegram:{chat}", msg["text"], when)

    def run(self) -> None:
        offset = 0
        print("Telegram bot running (Ctrl+C to stop)")
        while True:
            try:
                res = self.call("getUpdates", offset=offset, timeout=30, allowed_updates=["message"])
            except (urllib.error.URLError, TimeoutError) as e:
                print("network error, retrying:", e)
                time.sleep(5)
                continue
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                out = self.reply_to(upd)
                if out:
                    chat, text = out
                    for i in range(0, len(text), 4000):          # Telegram's limit is 4096 chars
                        self.call("sendMessage", chat_id=chat, text=text[i:i + 4000])
