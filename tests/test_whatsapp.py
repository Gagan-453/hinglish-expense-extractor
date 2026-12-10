"""Tests use an invented chat; no real messages."""

import datetime as dt
import json

from hinglish_expense import whatsapp as wa

ANDROID = """\
12/11/26, 9:41 pm - Messages and calls are end-to-end encrypted. No one outside of this chat can read them.
12/11/26, 9:42 pm - Aman Verma: bhai kal ka dinner 1200 ka tha
4 log the toh 300 bhej de
12/11/26, 9:43 pm - Riya: <Media omitted>
13/11/26, 10:05 am - Riya: aman maine gpay kar diya 300 <This message was edited>
13/11/26, 10:06 am - Riya: 5 baje milte hai
13/11/26, 10:07 am - Aman Verma: call me +91 98765 43210 or aman@okaxis
13/11/26, 10:08 am - Aman Verma: Riya ne add kiya
"""

IOS = """\
[11/13/26, 10:05:12 PM] Kabir: dedh sau ka petrol dalwaya
[11/13/26, 10:06:00 PM] Kabir: tere saath chalta hu
"""


def test_parse_android_multiline_and_skips():
    msgs = wa.parse_export(ANDROID)
    assert [m.sender for m in msgs] == ["Aman Verma", "Riya", "Riya", "Aman Verma", "Aman Verma"]
    assert msgs[0].text == "bhai kal ka dinner 1200 ka tha\n4 log the toh 300 bhej de"
    assert msgs[0].when == dt.datetime(2026, 11, 12, 21, 42)
    assert msgs[1].text == "aman maine gpay kar diya 300"          # edit marker stripped


def test_parse_ios_month_first():
    msgs = wa.parse_export(IOS)
    assert msgs[0].when == dt.datetime(2026, 11, 13, 22, 5)


def test_money_filter():
    assert wa.is_money("bhai 2.5k bhej de")
    assert wa.is_money("dedh sau ka petrol dalwaya")
    assert not wa.is_money("5 baje milte hai")
    assert not wa.is_money("tere saath chalta hu")


def test_import_pseudonymises_and_filters(tmp_path):
    exports = tmp_path / "whatsapp"
    exports.mkdir()
    (exports / "WhatsApp Chat with Aman Verma.txt").write_text(ANDROID)
    (exports / "WhatsApp Chat with Kabir.txt").write_text(IOS)
    out, ps = tmp_path / "money.jsonl", tmp_path / "pseudonyms.json"

    summary = wa.import_exports(exports, out, ps)
    recs = [json.loads(l) for l in out.read_text().splitlines()]
    blob = out.read_text().lower()

    assert summary["money_messages"] == len(recs) == 3
    for real in ["aman", "riya", "kabir", "98765", "okaxis"]:
        assert real not in blob
    assert {r["chat"] for r in recs} <= {"chat1", "chat2"}
    assert recs[0]["ref_date"] == "2026-11-12"

    # pseudonyms are stable across re-imports
    wa.import_exports(exports, out, ps)
    assert [json.loads(l) for l in out.read_text().splitlines()] == recs


def test_report_runs_and_stays_aggregate(tmp_path):
    exports = tmp_path / "whatsapp"
    exports.mkdir()
    (exports / "a.txt").write_text(ANDROID + IOS.replace("[11/13/26", "[13/11/26"))
    out = tmp_path / "money.jsonl"
    wa.import_exports(exports, out, tmp_path / "p.json")
    text = wa.report(out, tmp_path / "style.json", tmp_path / "private.md")
    assert "amount_parse_rate" in text
    assert "dinner" not in text and "bhej" not in text                # no message text on screen
    assert json.loads((tmp_path / "style.json").read_text())["n_messages"] == 3


def test_names_only_scrubbed_within_their_own_chat(tmp_path):
    exports = tmp_path / "whatsapp"
    exports.mkdir()
    (exports / "big_group.txt").write_text("12/11/26, 9:00 pm - Petrol Pump Deals: hello\n")
    (exports / "friend.txt").write_text("12/11/26, 9:05 pm - Kabir: kal 500 ka petrol bharwaya\n")
    out = tmp_path / "m.jsonl"
    wa.import_exports(exports, out, tmp_path / "p.json")
    assert "petrol" in out.read_text()        # a display name elsewhere must not erase real words


def test_runs_do_not_glue_numbers_across_punctuation():
    runs = lambda t: [r for r, _ in wa.amount_runs(t)]  # noqa: E731
    assert runs("12:30 pe milte, 250-300 lagega") == [["250"], ["300"]]
    assert runs("2.5k bhej") == [["2.5", "k"]]
    assert runs("teen sau pachaas diye") == [["teen", "sau", "pachaas"]]
    assert wa.count_ranges("250-300 lagega") == 1 and wa.count_ranges("4 - 4.5k") == 1
    assert wa.count_ranges("12:30 baje") == 0


def test_years_percentages_ratings_and_hashtags_are_not_amounts():
    runs = lambda t: [r for r, _ in wa.amount_runs(t)]  # noqa: E731
    assert runs("2015 ke sabse bada jhoot") == []
    assert runs("rotten tomatoes ne 59% diya, metacritic 68/100") == []
    assert runs("#254 welcome") == []
    assert runs("17 inchi biceps") == []
    assert runs("2015 rs ka recharge") == [["2015"]]     # a year-like number with currency is money
