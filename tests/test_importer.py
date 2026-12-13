import datetime as dt
import io
import json
import time
import zipfile

import pytest

from hinglish_expense.bot.core import Bot
from hinglish_expense.bot.store import Store
from hinglish_expense.web.importer import ChatImportError, Importer, parse_chat
from test_bot import Fake

# made-up chats (never real ones in tests)
WA = """10/03/26, 9:15 pm - Asha: 250 ka petrol, 80 chai
10/03/26, 9:16 pm - Ravi: ok see you
11/03/26, 8:01 am - Asha: kal dinner 1.2k, 4 logo mein split
11/03/26, 8:02 am - Asha: <Media omitted>
14/03/26, 1:00 pm - Asha: Rahul ne 500 diye
14/03/26, 1:05 pm - Asha: haan theek hai
20/02/26, 7:00 pm - Asha: 250 ka petrol, 80 chai
"""
TG = {"name": "Trip", "type": "private_group", "messages": [
    {"id": 1, "type": "message", "date": "2026-03-10T21:15:00", "from": "Asha", "text": "250 ka petrol, 80 chai"},
    {"id": 2, "type": "service", "date": "2026-03-10T21:16:00", "actor": "Ravi", "text": ""},
    {"id": 3, "type": "message", "date": "2026-03-11T08:01:00", "from": "Asha",
     "text": ["kal dinner 1.2k, ", {"type": "bold", "text": "4 logo mein split"}]},
]}


def test_parse_whatsapp_txt_zip_and_telegram():
    wa = parse_chat("chat.txt", WA.encode())
    assert [m.sender for m in wa].count("Asha") == 5 and wa[0].when == dt.datetime(2026, 3, 10, 21, 15)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("_chat.txt", WA)
    assert len(parse_chat("x.zip", buf.getvalue())) == len(wa)
    tg = parse_chat("result.json", json.dumps(TG).encode())
    assert [m.text for m in tg] == ["250 ka petrol, 80 chai", "kal dinner 1.2k, 4 logo mein split"]
    with pytest.raises(ChatImportError):
        parse_chat("notes.txt", b"just some notes")


def wait(job):
    for _ in range(200):
        if job.view()["state"] != "running":
            return job.view()
        time.sleep(0.01)
    raise AssertionError("scan did not finish")


def test_scan_filters_sender_date_money_then_commits_once():
    store = Store(":memory:")
    imp = Importer(Bot(store, Fake()), "web:test")
    info = imp.inspect("chat.txt", WA.encode())
    assert info["senders"][0] == {"name": "Asha", "count": 5}
    v = wait(imp.scan(info["upload"], "Asha", dt.date(2026, 3, 1)))
    # Feb message is before the date, Ravi isn't the sender, "haan theek hai" mentions no money
    assert v["total"] == 3 and v["skipped_no_money"] == 1 and v["not_expense"] == 1
    c = {x["text"]: x for x in v["candidates"]}
    # dates resolve against the message's own day: "kal" on 11 March is 10 March
    assert c["kal dinner 1.2k, 4 logo mein split"]["expenses"][0]["date"] == "2026-03-10"
    assert c["kal dinner 1.2k, 4 logo mein split"]["expenses"][0]["my_share"] in ("300", "300.00")
    ids = [x["cid"] for x in v["candidates"]]
    assert imp.commit(v["id"], ids) == {"added": 2, "duplicates": 0}
    assert len(store.between("web:test", dt.date(2026, 3, 1), dt.date(2026, 3, 31))) == 3
    assert imp.commit(v["id"], ids) == {"added": 0, "duplicates": 2}      # importing twice is safe
    v2 = wait(imp.scan(info["upload"], "Asha", dt.date(2026, 3, 1)))
    assert all(x["duplicate"] for x in v2["candidates"])
