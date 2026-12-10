import datetime as dt
import json

import pytest

from hinglish_expense import collect

DAY = dt.date(2026, 12, 12)


def test_real_scenarios_file_is_valid():
    scenarios = collect.load_scenarios()
    assert len(scenarios) >= 40
    assert all(s["prompt"] and s["tags"] for s in scenarios)


def test_order_is_deterministic_and_differs_between_contributors():
    sc = collect.load_scenarios()
    assert collect.sheet_order("c1", sc) == collect.sheet_order("c1", sc)
    assert collect.sheet_order("c1", sc) != collect.sheet_order("c2", sc)


def test_rejects_real_names(tmp_path):
    with pytest.raises(SystemExit):
        collect.write_sheets(["Rahul"], out_dir=tmp_path)


def test_txt_reply_round_trip(tmp_path):
    sc = collect.load_scenarios()
    order = collect.sheet_order("c1", sc)
    reply = tmp_path / "reply.txt"
    reply.write_text("1. kal 500 ka petrol\n2)  chai 20\n   aur biscuit\n3.\n")
    raw = tmp_path / "raw.jsonl"

    assert collect.ingest(reply, "c1", DAY, raw_path=raw) == 2
    recs = {r["scenario_id"]: r for r in map(json.loads, raw.read_text().splitlines())}
    assert recs[order[0]["id"]]["text"] == "kal 500 ka petrol"
    assert recs[order[1]["id"]]["text"] == "chai 20 aur biscuit"     # continuation line joined
    assert order[2]["id"] not in recs                                # blank = skipped
    assert recs[order[0]["id"]]["ref_date"] == "2026-12-12"

    # re-ingesting the same file is a no-op; changed content needs --replace
    assert collect.ingest(reply, "c1", DAY, raw_path=raw) == 0
    with pytest.raises(SystemExit):
        collect.ingest(reply, "c1", dt.date(2026, 12, 13), raw_path=raw)


def test_csv_reply(tmp_path):
    sheets = collect.write_sheets(["c2"], out_dir=tmp_path)
    csv_path = next(p for p in sheets if p.suffix == ".csv")
    lines = csv_path.read_text().splitlines()
    lines[1] = lines[1] + "250 ka petrol"                            # fill first message cell
    csv_path.write_text("\n".join(lines) + "\n")
    raw = tmp_path / "raw.jsonl"
    assert collect.ingest(csv_path, "c2", DAY, raw_path=raw) == 1
