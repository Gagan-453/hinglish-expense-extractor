"""What the bot does with one incoming message, independent of the chat app.

    reply = Bot(store, extractor).handle(user, text, received)

A message is either a command (help, undo, today, week, month, last, export) or an expense message,
which goes through the same pipeline as the evaluation: the model copies spans, the resolver turns
them into amounts and dates, and the result is stored. Replies are plain text so they look the same
on WhatsApp and Telegram.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from decimal import Decimal
from zoneinfo import ZoneInfo

from ..grounding import ungrounded_spans
from ..pipeline import Extractor
from ..resolve import resolve
from .store import Store

IST = ZoneInfo("Asia/Kolkata")

HELP = """Send expenses the way you'd text a friend:
  250 ka petrol, 80 chai
  kal raat dinner 1.2k, 4 logo mein split
  parso uber 340

Commands:
  today / week / month  - totals by category
  last   - last 10 expenses
  undo   - remove the last message's expenses
  export - all expenses as CSV
  help   - this message"""

FLAG_NOTES = {
    "date_unresolved": "couldn't read the date, used the day you sent it",
    "approximate_date": "date is approximate",
    "future_date": "that date is in the future",
    "split_unresolved": "couldn't read the split, logged the full amount",
}


def money(d: Decimal) -> str:
    return f"₹{d:,.0f}" if d == d.to_integral_value() else f"₹{d:,.2f}"


def day_word(d: dt.date, today: dt.date) -> str:
    delta = (today - d).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "yesterday"
    return d.strftime("%a %d %b") if d.year == today.year else d.strftime("%d %b %Y")


class Bot:
    def __init__(self, store: Store, extractor: Extractor):
        self.store, self.extractor = store, extractor

    def handle(self, user: str, text: str, received: dt.datetime | None = None) -> str:
        received = (received or dt.datetime.now(IST)).astimezone(IST)
        today = received.date()
        cmd = text.strip().lower().lstrip("/")
        if cmd in ("help", "start", "hi", "hello", "?"):
            return HELP
        if cmd == "undo":
            gone = self.store.undo(user)
            if not gone:
                return "Nothing to undo."
            return "Removed: " + ", ".join(f"{money(Decimal(a))} {i}" for a, i in gone)
        if cmd in ("today", "week", "month"):
            start = {"today": today, "week": today - dt.timedelta(days=today.weekday()),
                     "month": today.replace(day=1)}[cmd]
            return self.summary(user, start, today, {"today": "Today", "week": "This week",
                                                      "month": today.strftime("%B")}[cmd])
        if cmd in ("last", "list"):
            rows = self.store.last(user)
            if not rows:
                return "No expenses yet."
            return "\n".join(f"{day_word(d, today)}: {money(a)} {i} ({c})" for a, i, c, d in rows)
        if cmd == "export":
            return self.store.export_csv(user)
        return self.log(user, text, received)

    def log(self, user: str, text: str, received: dt.datetime) -> str:
        today = received.date()
        try:
            ext = self.extractor.extract(text)
        except Exception:
            return "Sorry, I couldn't read that. Try something like: 250 ka petrol"
        if ungrounded_spans(text, ext):
            return "Sorry, I couldn't read that reliably. Try rephrasing."
        if not ext.is_expense:
            return ("Not logged: that doesn't look like something you paid for "
                    "(someone else paying, money received, a price or a plan).")
        res = resolve(ext, today)
        if not res.expenses and not res.failed:
            return "Not logged: I couldn't find an amount."
        lines = []
        if res.expenses:
            self.store.add(user, text, received, res.expenses)
            lines.append(f"Logged {len(res.expenses)}:" if len(res.expenses) > 1 else "Logged:")
            for e in res.expenses:
                share = money(e.my_share)
                if e.my_share != e.amount:
                    share += f" (your share of {money(e.amount)})"
                lines.append(f"• {share} {e.item} · {e.category.value} · {day_word(e.date, today)}")
                lines += [f"  ! {FLAG_NOTES.get(f, f)}" for f in e.flags]
        for item, _why in res.failed:
            lines.append(f"Couldn't read the amount \"{item.amount}\" for {item.item}: not logged.")
        if res.expenses:
            lines.append("(reply undo to remove)")
        return "\n".join(lines)

    def summary(self, user: str, start: dt.date, end: dt.date, title: str) -> str:
        rows = self.store.between(user, start, end)
        if not rows:
            return f"{title}: nothing logged."
        by_cat: dict[str, Decimal] = defaultdict(Decimal)
        for a, _i, c, _d in rows:
            by_cat[c] += a
        total = sum(by_cat.values(), Decimal(0))
        lines = [f"{title}: {money(total)} ({len(rows)} expenses)"]
        lines += [f"  {c}: {money(a)}" for c, a in sorted(by_cat.items(), key=lambda kv: -kv[1])]
        return "\n".join(lines)
