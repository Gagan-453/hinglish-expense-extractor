"""Run an extractor over a labelled dataset and save a scored run.

    uv run python -m hinglish_expense.eval.run --extractor rules --data data/human/dev.jsonl
    uv run python -m hinglish_expense.eval.run --extractor rules --data data/synthetic/template_v0_seed2.jsonl --limit 500
    uv run python -m hinglish_expense.eval.leaderboard

Each run is saved to results/runs/<dataset>__<extractor>__<time>.json with the
aggregate metrics, bootstrap 95% confidence intervals, per-slice metrics and
every prediction (so error analysis never needs a re-run).

Bootstrap: resample the examples with replacement many times, recompute the
metric each time; the 2.5th and 97.5th percentiles give the interval. With a
few hundred examples these intervals are wide, and that is the honest answer.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import time
from pathlib import Path

from pydantic import ValidationError

from ..baselines import get_extractor
from ..schema import Extraction
from .metrics import ExampleScore, aggregate, score_example

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "results" / "runs"
CI_METRICS = ("exact_match", "record_f1", "e2e_exact", "is_expense_acc")


def bootstrap(scores: list[ExampleScore], n_boot: int = 1000, seed: int = 0) -> dict[str, list[float]]:
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {m: [] for m in CI_METRICS}
    for _ in range(n_boot):
        agg = aggregate([rng.choice(scores) for _ in scores])
        for m in CI_METRICS:
            if agg.get(m) is not None:
                samples[m].append(agg[m])
    ci = {}
    for m, vals in samples.items():
        if vals:
            vals.sort()
            ci[m] = [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]
    return ci


def slices(scores: list[ExampleScore], min_n: int = 5) -> dict[str, dict]:
    names = sorted({s for sc in scores for s in sc.slices})
    out = {}
    for name in names:
        sub = [sc for sc in scores if name in sc.slices]
        if len(sub) >= min_n:
            a = aggregate(sub)
            out[name] = {k: round(a[k], 4) if isinstance(a[k], float) else a[k]
                         for k in ("n", "exact_match", "record_f1", "e2e_exact")}
    return out


def evaluate(extractor, records: list[dict], score_e2e: bool = True) -> tuple[list[ExampleScore], list[dict]]:
    scores, preds = [], []
    for rec in records:
        t0 = time.perf_counter()
        try:
            pred = extractor.extract(rec["text"])
            if not isinstance(pred, Extraction):
                pred = Extraction.model_validate(pred)
            err = None
        except (ValidationError, ValueError, KeyError) as e:   # invalid output, not a crash
            pred, err = None, f"{type(e).__name__}: {e}"[:300]
        ms = (time.perf_counter() - t0) * 1000
        scores.append(score_example(rec, pred, ms, score_e2e))
        preds.append({"id": rec["id"], "text": rec["text"],
                      "pred": pred.model_dump(mode="json") if pred else None, "error": err,
                      "gold": rec["gold"], "exact": scores[-1].exact})
    return scores, preds


def save_run(name: str, data_path: Path, scores, preds, extra: dict | None = None) -> Path:
    agg = aggregate(scores)
    run = {"extractor": name, "dataset": str(data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path),
           "created": dt.datetime.now().isoformat(timespec="seconds"),
           "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in agg.items()},
           "ci95": bootstrap(scores), "slices": slices(scores), **(extra or {}), "predictions": preds}
    RUNS.mkdir(parents=True, exist_ok=True)
    out = RUNS / f"{data_path.stem}__{name}__{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(run, ensure_ascii=False, indent=1))
    return out


def load(path: Path, limit: int | None = None) -> list[dict]:
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    recs = [r for r in recs if not r.get("unsure")]          # unsure labels are not scored
    return recs[:limit] if limit else recs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--extractor", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-e2e", action="store_true", help="found data without send dates")
    a = p.parse_args(argv)
    records = load(a.data, a.limit)
    ex = get_extractor(a.extractor, records=records)
    scores, preds = evaluate(ex, records, not a.no_e2e)
    out = save_run(a.extractor, a.data, scores, preds)
    run = json.loads(out.read_text())
    print(f"{a.extractor} on {a.data.name} (n={len(records)}) -> {out.relative_to(ROOT)}")
    for k, v in run["metrics"].items():
        ci = run["ci95"].get(k)
        print(f"  {k:24s} {v}" + (f"   95% CI {ci}" if ci else ""))


if __name__ == "__main__":
    main()
