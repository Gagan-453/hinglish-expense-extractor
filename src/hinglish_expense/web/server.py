"""HTTP API + page for the web app. Binds to 127.0.0.1 only: it is a personal, local tool.

    GET    /                      the page (index.html)
    GET    /api/state?month=YYYY-MM   month summary + ledger
    POST   /api/log   {"text"}    run a message through the model; logs it if it is an expense
    DELETE /api/entries/<id>      remove a logged message and its expenses
    PATCH  /api/expenses/<id>     {"category"} fix a category
    GET    /api/export.csv        everything, as CSV
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections import defaultdict
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..bot.core import FLAG_NOTES, IST, Bot
from ..schema import Category, Extraction

PAGE = Path(__file__).with_name("index.html")
STATUS_TEXT = {
    "not_expense": "Not logged: not something you paid for (someone else paying, money received, a price or a plan).",
    "no_amount": "Not logged: couldn't find an amount.",
    "ungrounded": "Not logged: the model's answer didn't match the message, so it was discarded.",
    "error": "The model didn't answer. Is llama-server running?",
}


def spans(text: str, ext: Extraction | None) -> list[dict]:
    """Where each copied span sits in the message, for highlighting. Non-overlapping, in text order."""
    if not ext:
        return []
    low, taken, out = text.lower(), [], []
    for k, it in enumerate(ext.items):
        parts = [("amount", it.amount), ("item", it.item), ("date", it.date),
                 ("split", it.split.people if it.split else None)]
        for role, val in parts:
            if not val:
                continue
            start = 0
            while (i := low.find(val.lower(), start)) >= 0:
                if all(i >= e or i + len(val) <= s for s, e in taken):
                    taken.append((i, i + len(val)))
                    out.append({"start": i, "end": i + len(val), "role": role, "item": k})
                    break
                start = i + 1
    return sorted(out, key=lambda d: d["start"])


def month_range(month: str | None, today: dt.date) -> tuple[dt.date, dt.date]:
    if month and re.fullmatch(r"\d{4}-\d{2}", month):
        first = dt.date(int(month[:4]), int(month[5:]), 1)
    else:
        first = today.replace(day=1)
    nxt = (first + dt.timedelta(days=32)).replace(day=1)
    return first, nxt - dt.timedelta(days=1)


def state(bot: Bot, user: str, month: str | None) -> dict:
    today = dt.datetime.now(IST).date()
    first, last = month_range(month, today)
    rows = bot.store.between(user, first, last)
    by_cat: dict[str, Decimal] = defaultdict(Decimal)
    by_day: dict[str, Decimal] = defaultdict(Decimal)
    for share, _item, cat, d in rows:
        by_cat[cat] += share
        by_day[d.isoformat()] += share
    return {
        "today": today.isoformat(),
        "month": first.strftime("%Y-%m"),
        "month_name": first.strftime("%B %Y"),
        "days": (last - first).days + 1,
        "total": str(sum(by_cat.values(), Decimal(0))),
        "count": len(rows),
        "by_category": sorted(([c, str(a)] for c, a in by_cat.items()), key=lambda kv: -Decimal(kv[1])),
        "by_day": {d: str(a) for d, a in by_day.items()},
        "entries": bot.store.entries(user, 200),
        "categories": [c.value for c in Category],
        "flag_notes": FLAG_NOTES,
    }


def make_handler(bot: Bot, user: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                month = dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("month")
                return self._json(200, state(bot, user, month))
            if path == "/api/export.csv":
                return self._send(200, bot.store.export_csv(user).encode(), "text/csv; charset=utf-8",
                                  {"Content-Disposition": 'attachment; filename="expenses.csv"'})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/log":
                return self._json(404, {"error": "not found"})
            text = str(self._body().get("text", "")).strip()[:1000]
            if not text:
                return self._json(400, {"error": "empty message"})
            o = bot.record(user, text, dt.datetime.now(IST))
            self._json(200, {
                "status": o.status,
                "note": STATUS_TEXT.get(o.status, ""),
                "text": text,
                "spans": spans(text, o.extraction),
                "extraction": o.extraction.model_dump() if o.extraction else None,
                "entry": o.entry,
                "expenses": [e.model_dump(mode="json") for e in o.expenses],
                "failed": [{"amount": a, "item": i} for a, i in o.failed],
            })

        def do_DELETE(self):
            m = re.fullmatch(r"/api/entries/(\d+)", self.path)
            ok = bool(m) and bot.store.delete_entry(user, int(m.group(1)))
            self._json(200 if ok else 404, {"ok": ok})

        def do_PATCH(self):
            m = re.fullmatch(r"/api/expenses/(\d+)", self.path)
            cat = self._body().get("category")
            if not m or cat not in {c.value for c in Category}:
                return self._json(400, {"ok": False})
            ok = bot.store.set_category(user, int(m.group(1)), cat)
            self._json(200 if ok else 404, {"ok": ok})

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 100_000)) or b"{}")
            except ValueError:
                return {}
            return body if isinstance(body, dict) else {}

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):     # keep message text out of the console
            pass

    return Handler


def serve(bot: Bot, user: str, port: int = 8000) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(bot, user))
    print(f"open http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
