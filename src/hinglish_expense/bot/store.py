"""SQLite storage for logged expenses. One file, no server; lives in data/private (git-ignored).

Each incoming chat message that produced expenses is one *entry*; "undo" removes the last entry
with all its records, so a message like "petrol 250, chai 80" is undone as a whole.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from decimal import Decimal
from pathlib import Path

from ..schema import Expense

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    id INTEGER PRIMARY KEY,
    user TEXT NOT NULL,          -- "telegram:<chat id>" or "whatsapp:<phone>"
    text TEXT NOT NULL,          -- the message as sent (private, local only)
    received TEXT NOT NULL       -- ISO timestamp
);
CREATE TABLE IF NOT EXISTS expenses (
    id INTEGER PRIMARY KEY,
    entry_id INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
    user TEXT NOT NULL,
    amount TEXT NOT NULL,        -- Decimal as text: money stays exact
    my_share TEXT NOT NULL,
    item TEXT NOT NULL,
    category TEXT NOT NULL,
    date TEXT NOT NULL,          -- ISO date the money was spent
    flags TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS expenses_user_date ON expenses(user, date);
"""


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def add(self, user: str, text: str, received: dt.datetime, expenses: list[Expense]) -> int:
        with self.db:
            cur = self.db.execute("INSERT INTO entries (user, text, received) VALUES (?, ?, ?)",
                                  (user, text, received.isoformat(timespec="seconds")))
            entry = cur.lastrowid
            self.db.executemany(
                "INSERT INTO expenses (entry_id, user, amount, my_share, item, category, date, flags) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(entry, user, str(e.amount), str(e.my_share), e.item, e.category.value, e.date.isoformat(),
                  ",".join(e.flags)) for e in expenses])
        return entry

    def undo(self, user: str) -> list[tuple[str, str]]:
        """Delete the user's last entry; returns its (my_share, item) pairs, empty if none."""
        row = self.db.execute("SELECT id FROM entries WHERE user = ? ORDER BY id DESC LIMIT 1", (user,)).fetchone()
        if not row:
            return []
        gone = self.db.execute("SELECT my_share, item FROM expenses WHERE entry_id = ?", (row[0],)).fetchall()
        with self.db:
            self.db.execute("DELETE FROM entries WHERE id = ?", (row[0],))
        return gone

    def between(self, user: str, start: dt.date, end: dt.date) -> list[tuple[Decimal, str, str, dt.date]]:
        """(my_share, item, category, date) for start <= date <= end, oldest first."""
        rows = self.db.execute("SELECT my_share, item, category, date FROM expenses WHERE user = ? "
                               "AND date BETWEEN ? AND ? ORDER BY date, id",
                               (user, start.isoformat(), end.isoformat())).fetchall()
        return [(Decimal(a), i, c, dt.date.fromisoformat(d)) for a, i, c, d in rows]

    def last(self, user: str, n: int = 10) -> list[tuple[Decimal, str, str, dt.date]]:
        rows = self.db.execute("SELECT my_share, item, category, date FROM expenses WHERE user = ? "
                               "ORDER BY id DESC LIMIT ?", (user, n)).fetchall()
        return [(Decimal(a), i, c, dt.date.fromisoformat(d)) for a, i, c, d in rows][::-1]

    def export_csv(self, user: str) -> str:
        rows = self.db.execute("SELECT date, item, category, amount, my_share, flags FROM expenses "
                               "WHERE user = ? ORDER BY date, id", (user,)).fetchall()
        lines = ["date,item,category,amount,my_share,flags"]
        for r in rows:
            lines.append(",".join('"' + str(x).replace('"', '""') + '"' if "," in str(x) else str(x) for x in r))
        return "\n".join(lines) + "\n"

    # --- used by the web app ---

    def entries(self, user: str, n: int = 30) -> list[dict]:
        """The user's last n messages, newest first, each with the expenses it logged."""
        heads = self.db.execute("SELECT id, text, received FROM entries WHERE user = ? ORDER BY id DESC LIMIT ?",
                                (user, n)).fetchall()
        out = []
        for eid, text, received in heads:
            rows = self.db.execute("SELECT id, amount, my_share, item, category, date, flags FROM expenses "
                                   "WHERE entry_id = ? ORDER BY id", (eid,)).fetchall()
            out.append({"id": eid, "text": text, "received": received, "expenses": [
                {"id": i, "amount": a, "my_share": s, "item": it, "category": c, "date": d,
                 "flags": [f for f in fl.split(",") if f]} for i, a, s, it, c, d, fl in rows]})
        return out

    def delete_entry(self, user: str, entry_id: int) -> bool:
        with self.db:
            return self.db.execute("DELETE FROM entries WHERE id = ? AND user = ?", (entry_id, user)).rowcount > 0

    def set_category(self, user: str, expense_id: int, category: str) -> bool:
        with self.db:
            return self.db.execute("UPDATE expenses SET category = ? WHERE id = ? AND user = ?",
                                   (category, expense_id, user)).rowcount > 0

    def has_entry(self, user: str, text: str, received: dt.datetime) -> bool:
        """True if this exact message was already logged (so a chat can be imported twice safely)."""
        return self.db.execute("SELECT 1 FROM entries WHERE user = ? AND text = ? AND received = ?",
                               (user, text, received.isoformat(timespec="seconds"))).fetchone() is not None
