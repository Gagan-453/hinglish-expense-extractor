"""Import a chat export: find the expenses in one sender's messages since a date.

    WhatsApp: chat menu > More > Export chat > Without media  -> .txt (Android) or .zip (iPhone)
    Telegram Desktop: chat menu > Export chat history > JSON  -> result.json

Steps: parse the file -> keep one sender's messages on/after a date -> cheap money filter
(``whatsapp.is_money``: most chat messages never mention money, so most never reach the model)
-> model + resolver on each, with the message's own timestamp as "today", so "kal" in a March
message means a day in March -> candidates the user reviews before anything is stored.

Everything stays on this machine: the file is read by the local server and nothing is sent anywhere
except the local llama-server.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import threading
import uuid
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from ..bot.core import IST, Bot
from ..whatsapp import ChatMessage, is_money, parse_export


class ChatImportError(ValueError):
    pass


def parse_chat(filename: str, data: bytes) -> list[ChatMessage]:
    """A WhatsApp .txt/.zip or Telegram .json export -> messages (oldest first, naive local time)."""
    if data[:2] == b"PK":                                   # zip (iPhone WhatsApp, or a zipped export)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [n for n in z.namelist() if n.lower().endswith((".txt", ".json"))]
            if not names:
                raise ChatImportError("the zip has no .txt or .json chat file")
            name = next((n for n in names if n.endswith("_chat.txt")), names[0])
            return parse_chat(name, z.read(name))
    text = data.decode("utf-8-sig", errors="replace")
    if filename.lower().endswith(".json") or text.lstrip().startswith("{"):
        try:
            return telegram_messages(json.loads(text))
        except json.JSONDecodeError as e:
            raise ChatImportError(f"not a valid Telegram JSON export ({e.msg})") from None
    msgs = parse_export(text)
    if not msgs:
        raise ChatImportError("no messages found: is this a WhatsApp 'Export chat' .txt?")
    return msgs


def _telegram_text(t) -> str:
    if isinstance(t, str):
        return t
    return "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in t or [])


def telegram_messages(obj: dict) -> list[ChatMessage]:
    """Telegram Desktop JSON: one chat ({"messages": [...]}) or a full export ({"chats": {"list": [...]}})."""
    chats = obj.get("chats", {}).get("list") if "chats" in obj else [obj]
    out = []
    for chat in chats or []:
        for m in chat.get("messages", []):
            text = _telegram_text(m.get("text")).strip()
            if m.get("type") != "message" or not text or not m.get("from"):
                continue
            try:
                when = dt.datetime.fromisoformat(m["date"]).replace(tzinfo=None)
            except (KeyError, ValueError):
                continue
            out.append(ChatMessage(when, m["from"], text))
    if not out:
        raise ChatImportError("no text messages found in this Telegram export")
    return sorted(out, key=lambda m: m.when)


def summary(msgs: list[ChatMessage]) -> dict:
    counts = Counter(m.sender for m in msgs)
    return {"messages": len(msgs),
            "first": min(m.when for m in msgs).date().isoformat(),
            "last": max(m.when for m in msgs).date().isoformat(),
            "senders": [{"name": n, "count": c} for n, c in counts.most_common()]}


@dataclass
class Job:
    """One scan, run in a background thread; the page polls it."""

    id: str
    msgs: list[ChatMessage]
    total: int = 0
    done: int = 0
    skipped_no_money: int = 0
    not_expense: int = 0
    state: str = "running"                  # running | done | cancelled
    candidates: list[dict] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def view(self, since: int = 0) -> dict:
        with self.lock:
            return {"id": self.id, "state": self.state, "total": self.total, "done": self.done,
                    "skipped_no_money": self.skipped_no_money, "not_expense": self.not_expense,
                    "candidates": self.candidates[since:]}


class Importer:
    """Parsed uploads and scan jobs, in memory only (gone when the server stops)."""

    def __init__(self, bot: Bot, user: str, workers: int = 2):
        self.bot, self.user, self.workers = bot, user, workers
        self.uploads: dict[str, list[ChatMessage]] = {}
        self.jobs: dict[str, Job] = {}

    def inspect(self, filename: str, data: bytes) -> dict:
        msgs = parse_chat(filename, data)
        token = uuid.uuid4().hex
        self.uploads = {token: msgs}                         # keep only the latest upload
        return {"upload": token, **summary(msgs)}

    def scan(self, upload: str, sender: str, since: dt.date, until: dt.date | None = None) -> Job:
        from .server import spans                            # local import: server imports this module
        if upload not in self.uploads:
            raise ChatImportError("upload expired; choose the file again")
        picked = [m for m in self.uploads[upload] if m.sender == sender and m.when.date() >= since
                  and (until is None or m.when.date() <= until)]
        money = [m for m in picked if is_money(m.text)]
        job = Job(uuid.uuid4().hex, money, total=len(money), skipped_no_money=len(picked) - len(money))
        for old in self.jobs.values():
            old.cancel.set()
        self.jobs = {job.id: job}

        def one(i: int, m: ChatMessage):
            if job.cancel.is_set():
                return
            when = m.when.replace(tzinfo=IST)
            o = self.bot.analyse(m.text, when)
            with job.lock:
                job.done += 1
                if o.expenses or o.failed:
                    job.candidates.append({
                        "cid": i, "when": when.isoformat(timespec="minutes"), "text": m.text,
                        "spans": spans(m.text, o.extraction),
                        "expenses": [e.model_dump(mode="json") for e in o.expenses],
                        "failed": [{"amount": a, "item": it} for a, it in o.failed],
                        "duplicate": self.bot.store.has_entry(self.user, m.text, when)})
                else:
                    job.not_expense += 1

        def run():
            with ThreadPoolExecutor(self.workers) as pool:
                list(pool.map(lambda im: one(*im), enumerate(money)))
            with job.lock:
                job.candidates.sort(key=lambda c: c["when"])
                job.state = "cancelled" if job.cancel.is_set() else "done"

        threading.Thread(target=run, daemon=True).start()
        return job

    def commit(self, job_id: str, cids: list[int]) -> dict:
        """Store the chosen candidates exactly as reviewed; messages already in the store are skipped."""
        job = self.jobs.get(job_id)
        if not job:
            raise ChatImportError("scan expired; scan again")
        from ..schema import Expense
        added = dup = 0
        chosen = set(cids)
        for c in job.candidates:
            if c["cid"] not in chosen or not c["expenses"]:
                continue
            when = dt.datetime.fromisoformat(c["when"])
            if self.bot.store.has_entry(self.user, c["text"], when):
                dup += 1
                continue
            self.bot.store.add(self.user, c["text"], when, [Expense.model_validate(e) for e in c["expenses"]])
            added += 1
        return {"added": added, "duplicates": dup}
