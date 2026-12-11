import json

from hinglish_expense.train import prepare as P


def test_chat_has_short_prompt_and_compact_answer():
    gold = {"is_expense": True, "items": [{"amount": "250", "item": "petrol", "category": "fuel",
                                           "date": "kal", "split": None}]}
    msgs = P.chat("kal 250 ka petrol", gold)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert json.loads(msgs[2]["content"]) == gold
    assert list(json.loads(msgs[2]["content"])["items"][0]) == ["amount", "item", "category", "date", "split"]
    assert len(P.chat("x")) == 2                                  # inference: no answer


def test_val_split_is_stable_by_id():
    assert P.is_val("synth-11-000123") == P.is_val("synth-11-000123")
    share = sum(P.is_val(f"id-{i}") for i in range(4000)) / 4000
    assert 0.03 < share < 0.07


def test_leakage_detects_near_copies(tmp_path):
    train = ["kal 250 ka petrol aur 80 ki chai pe gaye", "something else entirely here today"]
    assert P.leakage(train, ["kal 250 ka petrol aur 80 ki chai pe gaye yaar"]) == 1
    assert P.leakage(train, ["completely different message about rent"]) == 0


def test_build_refuses_verbatim_real_message(tmp_path):
    src, real = tmp_path / "s.jsonl", tmp_path / "r.jsonl"
    rec = {"id": "a", "text": "chai 50", "gold": {"is_expense": True, "items": [
        {"amount": "50", "item": "chai", "category": "food", "date": None, "split": None}]}}
    src.write_text(json.dumps(rec) + "\n")
    real.write_text(json.dumps({"text": "Chai 50!"}) + "\n")
    import pytest
    with pytest.raises(SystemExit):
        P.build([src], [real], tmp_path / "out.jsonl")
