import random
from decimal import Decimal

import pytest

from hinglish_expense.datagen.generate import (english_words, generate, hindi_words, indian_commas,
                                              render_amount)
from hinglish_expense.grounding import ungrounded_spans
from hinglish_expense.resolve.numbers import parse_number
from hinglish_expense.schema import Extraction


@pytest.mark.parametrize("n", [21, 99, 125, 150, 175, 250, 350, 999, 1500, 2500, 12000, 150000])
def test_hindi_words_round_trip(n):
    w = hindi_words(n, random.Random(n))
    assert w is not None and parse_number(w) == Decimal(n)


def test_other_renderings():
    assert indian_commas(1500000) == "15,00,000" and indian_commas(1200) == "1,200"
    assert english_words(300) == "three hundred" and english_words(37) is None
    rng = random.Random(0)
    for _ in range(300):
        before, span, after = render_amount(2500, rng)
        assert parse_number(span) == Decimal(2500)          # currency stays outside the span


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_example_is_grounded_and_valid(seed):
    records, stats = generate(300, seed, noise_model={})
    assert len(records) == 300
    for r in records:
        gold = Extraction.model_validate(r["gold"])
        assert ungrounded_spans(r["text"], gold) == []
    assert stats["accepted"] == 300


def test_generation_is_reproducible():
    a, _ = generate(50, 7, noise_model={})
    b, _ = generate(50, 7, noise_model={})
    assert a == b


def test_v1_adds_hard_negatives_and_stays_valid():
    from hinglish_expense.datagen.generate import generate
    recs, stats = generate(300, 5, {}, "v1")
    neg = sum(not r["gold"]["is_expense"] for r in recs)
    assert 0.3 < neg / len(recs) < 0.5
    assert any(r["kind"].startswith("neg_") for r in recs)
    assert all(r["source"] == "template_v1" for r in recs)


def test_v2_compound_items_are_one_item_covering_both_things():
    from hinglish_expense.datagen.generate import generate
    recs, _ = generate(400, 7, {}, "v2")
    comp = [r for r in recs if "compound" in r["kind"]]
    assert comp, "v2 should produce shared-amount items"
    joiners = (" and ", " aur ", " + ", " & ", " ")
    assert all(any(any(j in it["item"] for j in joiners) for it in r["gold"]["items"]) for r in comp)
    assert any("qualified" in r["kind"] for r in recs)


def test_v3_splits_any_item_and_mixes_in_non_spend():
    recs, _ = generate(1500, seed=7, noise_model={}, version="v3")
    multi_split = [r for r in recs if len(r["gold"]["items"]) > 1
                   and any(i["split"] for i in r["gold"]["items"])]
    assert multi_split
    # a split is not always on the only/last item: some multi-item messages split an earlier item
    assert any(r["gold"]["items"][-1]["split"] is None for r in multi_split)
    mixed = [r for r in recs if "_mixed_" in r["kind"]]
    assert mixed and all(r["gold"]["is_expense"] for r in mixed)
    for r in mixed:                     # the "not mine" clause adds an amount that is not labelled
        assert not ungrounded_spans(r["text"], Extraction.model_validate(r["gold"]))


def test_v3b_mixes_less_and_only_clear_non_spend():
    v3, _ = generate(1500, seed=7, noise_model={}, version="v3")
    v3b, _ = generate(1500, seed=7, noise_model={}, version="v3b")
    mixed = [r for r in v3b if "_mixed_" in r["kind"]]
    assert 0 < len(mixed) < sum("_mixed_" in r["kind"] for r in v3)
    assert {r["kind"].split("_mixed_")[1] for r in mixed} <= {"other_paid", "received", "loan"}
