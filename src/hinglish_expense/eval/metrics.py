"""Compare a predicted Extraction with the gold one.

Two levels (PLAN.md D1):
* extraction level – did the extractor copy the right spans?
* end-to-end level – after the (shared) resolver, are ₹ amount, share and date right?

Records inside a message are matched before scoring, because a model may list
expenses in a different order or miss one. Matching maximises total similarity
over all pairings (optimal assignment, brute force: messages have few items).
"""

from __future__ import annotations

import datetime as dt
import itertools
import re
from dataclasses import dataclass, field

from ..grounding import ungrounded_spans
from ..resolve import resolve
from ..resolve.dates import resolve_date
from ..resolve.numbers import UnparseableNumber, parse_count, parse_number
from ..schema import ExtractedItem, Extraction

FIELDS = ("amount", "item", "category", "date", "split")
_PUNCT = re.compile(r"^[\s.,!?;:'\"()-]+|[\s.,!?;:'\"()-]+$")


def norm(s: str | None) -> str | None:
    if s is None:
        return None
    return _PUNCT.sub("", re.sub(r"\s+", " ", s.lower()))


def _value(span: str):
    try:
        return parse_number(span)
    except UnparseableNumber:
        return None


def amount_ok(p: str, g: str) -> bool:
    if norm(p) == norm(g):
        return True
    pv, gv = _value(p), _value(g)
    return pv is not None and pv == gv


def item_f1(p: str, g: str) -> float:
    pt, gt = norm(p).split(), norm(g).split()
    common = sum(min(pt.count(w), gt.count(w)) for w in set(pt))
    if not common:
        return 0.0
    prec, rec = common / len(pt), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def date_ok(p: str | None, g: str | None, ref: dt.date | None) -> bool:
    if norm(p) == norm(g):
        return True
    if ref is None or p is None or g is None:
        return False
    return resolve_date(p, ref)[0] == resolve_date(g, ref)[0]


def split_ok(p, g) -> bool:
    if p is None or g is None:
        return p is None and g is None
    if p.includes_me != g.includes_me:
        return False
    if norm(p.people) == norm(g.people):
        return True
    try:
        return parse_count(p.people) == parse_count(g.people)
    except UnparseableNumber:
        return False


def field_results(p: ExtractedItem, g: ExtractedItem, ref: dt.date | None) -> dict[str, bool]:
    return {"amount": amount_ok(p.amount, g.amount), "item": norm(p.item) == norm(g.item),
            "category": p.category == g.category, "date": date_ok(p.date, g.date, ref),
            "split": split_ok(p.split, g.split)}


def similarity(p: ExtractedItem, g: ExtractedItem) -> float:
    return 2 * amount_ok(p.amount, g.amount) + item_f1(p.item, g.item) + 0.5 * (p.category == g.category)


def match(pred: list[ExtractedItem], gold: list[ExtractedItem]) -> list[tuple[int, int]]:
    """Pairs (pred_index, gold_index) maximising total similarity; zero-similarity pairs dropped."""
    if not pred or not gold:
        return []
    small, large, flip = (pred, gold, False) if len(pred) <= len(gold) else (gold, pred, True)
    best, best_pairs = -1.0, []
    if len(large) > 7:                                    # guard against factorial blow-up: greedy
        pairs, used = [], set()
        for i, s in enumerate(small):
            j = max((j for j in range(len(large)) if j not in used),
                    key=lambda j: similarity(s, large[j]) if not flip else similarity(large[j], s))
            used.add(j)
            pairs.append((i, j))
        candidates = [pairs]
    else:
        candidates = [list(zip(range(len(small)), perm)) for perm in itertools.permutations(range(len(large)), len(small))]
    for pairs in candidates:
        score = sum(similarity(small[i], large[j]) if not flip else similarity(large[j], small[i]) for i, j in pairs)
        if score > best:
            best, best_pairs = score, pairs
    out = [(j, i) if flip else (i, j) for i, j in best_pairs]
    return [(pi, gi) for pi, gi in out if similarity(pred[pi], gold[gi]) > 0]


@dataclass
class ExampleScore:
    id: str
    valid: bool                      # extractor produced a schema-valid Extraction
    is_expense_ok: bool
    exact: bool                      # everything right at extraction level
    n_pred: int
    n_gold: int
    n_correct: int                   # matched records with all fields right
    field_correct: dict[str, int] = field(default_factory=dict)   # over gold records
    n_ungrounded: int = 0
    n_spans: int = 0
    e2e_exact: bool | None = None    # resolved values all right (None if not scored)
    latency_ms: float = 0.0
    slices: list[str] = field(default_factory=list)


def score_example(rec: dict, pred: Extraction | None, latency_ms: float = 0.0,
                  score_e2e: bool = True) -> ExampleScore:
    gold = Extraction.model_validate(rec["gold"])
    ref = dt.date.fromisoformat(rec["ref_date"]) if rec.get("ref_date") else None
    slices = list(rec.get("tags", [])) + ([rec["kind"]] if rec.get("kind") else [])
    if pred is None:                                     # invalid output counts as predicting nothing
        return ExampleScore(rec["id"], False, False, False, 0, len(gold.items), 0,
                            {f: 0 for f in FIELDS}, latency_ms=latency_ms, slices=slices,
                            e2e_exact=False if score_e2e and ref else None)

    pairs = match(pred.items, gold.items)
    fc = {f: 0 for f in FIELDS}
    n_correct = 0
    for pi, gi in pairs:
        res = field_results(pred.items[pi], gold.items[gi], ref)
        for f, ok in res.items():
            fc[f] += ok
        n_correct += all(res.values())
    is_exp_ok = pred.is_expense == gold.is_expense
    exact = is_exp_ok and n_correct == len(gold.items) == len(pred.items)
    n_spans = sum(1 + 1 + (it.date is not None) + (it.split is not None) for it in pred.items)

    e2e = None
    if score_e2e and ref is not None and not rec.get("expected_unresolved"):
        want = rec.get("resolved") or [e.model_dump(mode="json") for e in resolve(gold, ref).expenses]
        got = [e.model_dump(mode="json") for e in resolve(pred, ref).expenses]
        key = lambda e: (str(e["amount"]), str(e["my_share"]), str(e["date"]))  # noqa: E731
        e2e = is_exp_ok and sorted(map(key, got)) == sorted(map(key, want))

    return ExampleScore(rec["id"], True, is_exp_ok, exact, len(pred.items), len(gold.items), n_correct, fc,
                        len(ungrounded_spans(rec["text"], pred)), n_spans, e2e, latency_ms, slices)


def aggregate(scores: list[ExampleScore]) -> dict:
    n = len(scores)
    if not n:
        return {}
    tp = sum(s.n_correct for s in scores)
    n_pred, n_gold = sum(s.n_pred for s in scores), sum(s.n_gold for s in scores)
    prec, rec = tp / n_pred if n_pred else 0.0, tp / n_gold if n_gold else 0.0
    e2e = [s.e2e_exact for s in scores if s.e2e_exact is not None]
    lat = sorted(s.latency_ms for s in scores)
    return {
        "n": n,
        "exact_match": sum(s.exact for s in scores) / n,
        "is_expense_acc": sum(s.is_expense_ok for s in scores) / n,
        "record_precision": prec, "record_recall": rec,
        "record_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        **{f"field_{f}": sum(s.field_correct.get(f, 0) for s in scores) / n_gold if n_gold else None
           for f in FIELDS},
        "e2e_exact": sum(e2e) / len(e2e) if e2e else None,
        "valid_rate": sum(s.valid for s in scores) / n,
        "hallucinated_span_rate": (sum(s.n_ungrounded for s in scores) / max(sum(s.n_spans for s in scores), 1)),
        "latency_p50_ms": lat[len(lat) // 2], "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))],
    }
