import json

from hinglish_expense import label as L

MSG = {"id": "c1-s11", "contributor": "c1", "scenario_id": "s11", "tags": ["multi"],
       "text": "Kal 250 ka petrol, aur 80 chai pe", "ref_date": "2026-12-10"}


def scripted(answers):
    it = iter(answers)
    out: list[str] = []
    return L.Labeler(input_fn=lambda _: next(it), print_fn=lambda *a: out.append(" ".join(map(str, a)))), out


def test_select_words_returns_exact_substring():
    assert L.select_words(MSG["text"], "#4") == "petrol"          # trailing comma trimmed
    assert L.select_words(MSG["text"], "#2-4") == "250 ka petrol"
    assert L.select_words(MSG["text"], "#99") is None


def test_full_labelling_flow(tmp_path):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [MSG])
    lab, log = scripted([
        "y",
        "250", "#4", "fuel", "Kal", "",          # item 1: date typed; no split
        "290",                                   # not in message -> re-prompted
        "80", "chai", "1", "^", "",              # item 2: category by number, date carried with ^
        "",                                      # done
        "a",
    ])
    assert L.run_labeling("human", "a1", labeler=lab, paths=(raw, out)) == 1
    rec = L.read_jsonl(out)[0]
    assert rec["gold"]["items"][1] == {"amount": "80", "item": "chai", "category": "food",
                                       "date": "Kal", "split": None}
    assert [r["date"] for r in rec["resolved"]] == ["2026-12-09", "2026-12-09"]
    assert rec["tags"] == ["multi"] and rec["resolver_wrong"] is False
    assert any("not found in the message" in line for line in log)
    # already done -> nothing left to label
    assert L.run_labeling("human", "a1", labeler=scripted([])[0], paths=(raw, out)) == 0


def test_not_expense_and_split(tmp_path):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [
        {"id": "x1", "text": "salary aa gayi", "ref_date": "2026-12-10"},
        {"id": "x2", "text": "teen dosto ke saath 900 ka pizza", "ref_date": "2026-12-10"},
    ])
    lab, _ = scripted(["n", "a",
                       "y", "900", "pizza", "food", "", "teen", "n", "", "a"])
    L.run_labeling("human", "a1", labeler=lab, paths=(raw, out))
    recs = {r["id"]: r for r in L.read_jsonl(out)}
    assert recs["x1"]["gold"] == {"is_expense": False, "items": []}
    assert recs["x2"]["resolved"][0]["my_share"] == "225.00"


def test_unresolvable_amount_must_be_corrected(tmp_path):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [{"id": "x3", "text": "250-300 ka jacket", "ref_date": "2026-12-10"}])
    lab, log = scripted(["y", "250-300", "jacket", "shopping", "", "", "",
                         "a",                                        # refused
                         "r", "275", "", "", "range"])
    L.run_labeling("human", "a1", labeler=lab, paths=(raw, out))
    rec = L.read_jsonl(out)[0]
    assert rec["resolver_wrong"] and rec["resolved"][0]["amount"] == "275"
    assert any("could not be resolved" in line for line in log)


def test_quit_keeps_progress(tmp_path):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [{"id": "a", "text": "hi", "ref_date": "2026-12-10"},
                        {"id": "b", "text": "hello", "ref_date": "2026-12-10"}])
    lab, _ = scripted(["n", "a", "q"])
    assert L.run_labeling("human", "a1", labeler=lab, paths=(raw, out)) == 1
    assert [r["id"] for r in L.read_jsonl(out)] == ["a"]


def test_split_is_stable_and_roughly_one_third():
    ids = [f"c{c}-s{s:02d}" for c in range(1, 7) for s in range(1, 50)]
    first = {i: L.split_of(i) for i in ids}
    assert first == {i: L.split_of(i) for i in ids}
    dev = sum(v == "dev" for v in first.values()) / len(ids)
    assert 0.25 < dev < 0.42


def test_check_detects_resolver_regression(tmp_path):
    out = tmp_path / "labeled.jsonl"
    rec = {"id": "z", "text": "kal 250 petrol", "ref_date": "2026-12-10",
           "gold": {"is_expense": True, "items": [{"amount": "250", "item": "petrol",
                                                   "category": "fuel", "date": "kal", "split": None}]},
           "resolved": [{"amount": "250", "my_share": "250", "item": "petrol", "category": "fuel",
                         "date": "2026-12-09", "flags": []}]}
    out.write_text(json.dumps(rec) + "\n")
    assert L.check(out) == []
    rec["resolved"][0]["date"] = "2026-12-08"     # pretend the human confirmed a different date
    out.write_text(json.dumps(rec) + "\n")
    assert "REGRESSION" in L.check(out)[0]


def test_range_can_be_marked_correctly_unresolvable(tmp_path):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [{"id": "r1", "text": "200-250 ka auto", "ref_date": "2026-12-10"}])
    lab, _ = scripted(["y", "200-250", "auto", "transport", "", "", "", "x", "range"])
    L.run_labeling("human", "a1", labeler=lab, paths=(raw, out))
    rec = L.read_jsonl(out)[0]
    assert rec["expected_unresolved"] is True and rec["resolver_wrong"] is False
    assert rec["guidelines"] == "v0.2"


# ---------------------------------------------------------------- review mode

DRAFT = {"is_expense": True, "items": [
    {"amount": "250", "item": "petrol", "category": "fuel", "date": "Kal", "split": None},
    {"amount": "80", "item": "chai", "category": "food", "date": "Kal", "split": None}]}


def review_setup(tmp_path, draft, msg=MSG):
    raw, out = tmp_path / "raw.jsonl", tmp_path / "x_labeled.jsonl"
    L.write_jsonl(raw, [msg])
    L.write_jsonl(L.drafts_path(out), [{"id": msg["id"], "model": "m", "draft": draft}])
    return raw, out


def test_review_accept_with_enter(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "should_plant", lambda _: False)
    raw, out = review_setup(tmp_path, DRAFT)
    lab, _ = scripted([""])
    assert L.run_labeling("wild", "a1", labeler=lab, paths=(raw, out), review=True) == 1
    rec = L.read_jsonl(out)[0]
    assert rec["gold"] == DRAFT and rec["drafted_by"] == "m" and rec["review"] == "accepted"
    assert [r["date"] for r in rec["resolved"]] == ["2026-12-09", "2026-12-09"]


def test_planted_error_missed_then_real_draft_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "should_plant", lambda _: True)
    raw, out = review_setup(tmp_path, DRAFT)
    lab, log = scripted(["", ""])                          # misses the plant, then accepts the real draft
    L.run_labeling("wild", "a1", labeler=lab, paths=(raw, out), review=True)
    assert L.read_jsonl(out)[0]["gold"] == DRAFT           # the planted category is never saved
    assert any("attention check" in line for line in log)
    assert L.read_jsonl(tmp_path / "x_labeled_attention.jsonl") == [{"id": MSG["id"], "caught": False}]


def test_planted_error_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "should_plant", lambda _: True)
    raw, out = review_setup(tmp_path, DRAFT)
    lab, _ = scripted(["f", ""])
    L.run_labeling("wild", "a1", labeler=lab, paths=(raw, out), review=True)
    assert L.read_jsonl(out)[0]["gold"] == DRAFT
    assert L.read_jsonl(tmp_path / "x_labeled_attention.jsonl")[0]["caught"] is True


def test_planted_changes_exactly_one_category():
    ex = L.Extraction.model_validate(DRAFT)
    p = L.planted(ex, "any-id")
    diffs = [(a, b) for a, b in zip(ex.items, p.items) if a != b]
    assert len(diffs) == 1 and diffs[0][0].category != diffs[0][1].category


def test_fix_and_ungrounded_draft_fall_back_to_hand_labelling(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "should_plant", lambda _: False)
    hand = ["y", "250", "#4", "fuel", "Kal", "", "", "a"]
    raw, out = review_setup(tmp_path, DRAFT)
    lab, _ = scripted(["f"] + hand)
    L.run_labeling("wild", "a1", labeler=lab, paths=(raw, out), review=True)
    rec = L.read_jsonl(out)[0]
    assert rec["review"] == "fixed" and len(rec["gold"]["items"]) == 1

    bad = {"is_expense": True, "items": [dict(DRAFT["items"][0], item="diesel")]}   # not in the message
    raw, out = review_setup(tmp_path, bad)
    out.unlink()
    lab, log = scripted(hand)
    L.run_labeling("wild", "a1", labeler=lab, paths=(raw, out), review=True)
    assert any("no usable draft" in line for line in log)
    assert L.read_jsonl(out)[0]["review"] == "fixed"


def test_expense_without_item(tmp_path):
    msg = dict(MSG, id="x1", text="kal 500 gaye yaar")
    raw, out = tmp_path / "raw.jsonl", tmp_path / "labeled.jsonl"
    L.write_jsonl(raw, [msg])
    lab, _ = scripted(["y", "500", "", "", "a"])     # amount, no item -> dropped; done; accept
    L.run_labeling("human", "a1", labeler=lab, paths=(raw, out))
    assert L.read_jsonl(out)[0]["gold"] == {"is_expense": True, "items": []}


def test_recheck_keep_fix_and_not_expense(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "should_plant", lambda _: False)
    msgs = [dict(MSG, id=f"m{i}") for i in range(3)]
    raw, out = tmp_path / "raw.jsonl", tmp_path / "x_labeled.jsonl"
    L.write_jsonl(raw, msgs)
    L.write_jsonl(L.drafts_path(out), [{"id": m["id"], "model": "m", "draft": DRAFT} for m in msgs])
    L.run_labeling("wild", "a1", labeler=scripted(["", "", ""])[0], paths=(raw, out), review=True)
    lab, _ = scripted(["",                                            # m0 kept
                       "f", "y", "250", "#4", "fuel", "Kal", "", "", "a",   # m1 fixed to one item
                       "n"])                                          # m2 not an expense
    assert L.run_recheck("wild", "a1", labeler=lab, paths=(raw, out)) == 3
    recs = {r["id"]: r for r in L.read_jsonl(out)}
    assert all(r["rechecked"] for r in recs.values())
    assert recs["m0"]["gold"] == DRAFT
    assert len(recs["m1"]["gold"]["items"]) == 1 and recs["m1"]["drafted_by"] == "m"
    assert recs["m2"]["gold"]["is_expense"] is False
    assert L.run_recheck("wild", "a1", labeler=scripted([])[0], paths=(raw, out)) == 0   # nothing left
