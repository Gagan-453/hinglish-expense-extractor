from hinglish_expense.eval.metrics import aggregate, match, score_example
from hinglish_expense.eval.run import bootstrap
from hinglish_expense.schema import Category, ExtractedItem, Extraction, Split

REC = {"id": "x", "text": "Kal 250 ka petrol, aur 80 chai pe", "ref_date": "2026-12-10",
       "gold": {"is_expense": True, "items": [
           {"amount": "250", "item": "petrol", "category": "fuel", "date": "Kal", "split": None},
           {"amount": "80", "item": "chai", "category": "food", "date": "Kal", "split": None}]}}


def item(a, i, c, d="Kal", split=None):
    return ExtractedItem(amount=a, item=i, category=c, date=d, split=split)


def test_order_does_not_matter():
    pred = Extraction(is_expense=True, items=[item("80", "chai", Category.FOOD), item("250", "petrol", Category.FUEL)])
    s = score_example(REC, pred)
    assert s.exact and s.n_correct == 2 and s.e2e_exact


def test_missing_item_and_wrong_category():
    pred = Extraction(is_expense=True, items=[item("250", "petrol", Category.TRANSPORT)])
    s = score_example(REC, pred)
    assert not s.exact and s.n_correct == 0 and s.field_correct["amount"] == 1 and s.field_correct["category"] == 0
    a = aggregate([s])
    assert a["record_recall"] == 0 and a["field_amount"] == 0.5


def test_equivalent_spans_count_as_correct():
    # "kal" vs "Kal" (case), and a date span that resolves to the same day
    pred = Extraction(is_expense=True, items=[item("250", "petrol", Category.FUEL, "kal"),
                                              item("80", "chai", Category.FOOD, "yesterday")])
    assert score_example(REC, pred).exact


def test_invalid_output_and_hallucination():
    s = score_example(REC, None)
    assert not s.valid and s.n_correct == 0 and s.e2e_exact is False
    pred = Extraction(is_expense=True, items=[item("90", "chai", Category.FOOD)])
    assert score_example(REC, pred).n_ungrounded == 1


def test_split_scoring():
    rec = {"id": "s", "text": "teen dosto ke saath 900 ka pizza", "ref_date": "2026-12-10",
           "gold": {"is_expense": True, "items": [{"amount": "900", "item": "pizza", "category": "food",
                                                   "date": None, "split": {"people": "teen", "includes_me": False}}]}}
    good = Extraction(is_expense=True, items=[item("900", "pizza", Category.FOOD, None, Split(people="teen", includes_me=False))])
    bad = Extraction(is_expense=True, items=[item("900", "pizza", Category.FOOD, None, Split(people="teen", includes_me=True))])
    assert score_example(rec, good).e2e_exact
    s = score_example(rec, bad)
    assert not s.exact and s.e2e_exact is False         # 900/3 vs 900/4: the share differs


def test_match_drops_unrelated_pairs():
    assert match([item("999", "shoes", Category.SHOPPING)], [item("80", "chai", Category.FOOD)]) == []


def test_bootstrap_interval_contains_point_estimate():
    scores = [score_example(REC, None)] * 30 + [score_example(REC, Extraction.model_validate(REC["gold"]))] * 70
    ci = bootstrap(scores, n_boot=300)
    assert ci["exact_match"][0] < 0.7 < ci["exact_match"][1]


def test_paired_bootstrap_detects_consistent_gain():
    from hinglish_expense.eval.compare import paired
    a = [1] * 60 + [0] * 40
    b = [1] * 40 + [0] * 60                 # A right on 20 extra messages, never worse
    r = paired(a, b)
    assert r["diff"] == 0.2 and r["ci95"][0] > 0 and r["only_a"] == 20 and r["only_b"] == 0
    same = paired(a, a)
    assert same["diff"] == 0 and same["ci95"] == (0.0, 0.0)
