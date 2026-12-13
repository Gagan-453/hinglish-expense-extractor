import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from hinglish_expense.bot.core import Bot
from hinglish_expense.bot.store import Store
from hinglish_expense.schema import Extraction
from hinglish_expense.web.server import make_handler, month_range, spans
from test_bot import Fake

import datetime as dt


def server():
    bot = Bot(Store(":memory:"), Fake())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(bot, "web:test"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def call(base, path, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw.decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_spans_highlight_copied_text_without_overlap():
    ext = Extraction.model_validate({"is_expense": True, "items": [
        {"amount": "1.2k", "item": "dinner", "category": "food", "date": "kal",
         "split": {"people": "4", "includes_me": True}}]})
    got = [(s["role"], "kal dinner 1.2k, 4 logo mein split"[s["start"]:s["end"]]) for s in
           spans("kal dinner 1.2k, 4 logo mein split", ext)]
    assert got == [("date", "kal"), ("item", "dinner"), ("amount", "1.2k"), ("split", "4")]


def test_month_range():
    assert month_range("2026-02", dt.date(2026, 12, 1)) == (dt.date(2026, 2, 1), dt.date(2026, 2, 28))
    assert month_range("junk", dt.date(2026, 12, 13)) == (dt.date(2026, 12, 1), dt.date(2026, 12, 31))


def test_log_state_edit_delete_export():
    srv, base = server()
    try:
        code, r = call(base, "/api/log", "POST", {"text": "250 ka petrol, 80 chai"})
        assert code == 200 and r["status"] == "logged" and len(r["expenses"]) == 2 and r["entry"]
        _, r2 = call(base, "/api/log", "POST", {"text": "Rahul ne 500 diye"})
        assert r2["status"] == "not_expense" and r2["entry"] is None and r2["note"].startswith("Not logged")
        _, s = call(base, "/api/state")
        assert s["total"] == "330" and s["count"] == 2 and s["by_category"][0] == ["fuel", "250"]
        exp = s["entries"][0]["expenses"][1]
        assert call(base, f"/api/expenses/{exp['id']}", "PATCH", {"category": "groceries"})[0] == 200
        assert call(base, f"/api/expenses/{exp['id']}", "PATCH", {"category": "nonsense"})[0] == 400
        assert "groceries" in call(base, "/api/export.csv")[1]
        assert call(base, f"/api/entries/{r['entry']}", "DELETE")[0] == 200
        assert call(base, "/api/state")[1]["count"] == 0
        assert call(base, "/api/log", "POST", {"text": "  "})[0] == 400
    finally:
        srv.shutdown()
