"""Per-kind accuracy on the probe set from a run file: python scripts/probe_report.py <run.json> [-v]"""
import json, sys
from collections import defaultdict
run = json.load(open(sys.argv[1]))
kinds = {json.loads(l)["id"]: json.loads(l)["kind"] for l in open("data/probes/probes_v1.jsonl")}
tot, ok = defaultdict(int), defaultdict(int)
for p in run["predictions"]:
    k = kinds[p["id"]]; tot[k] += 1; ok[k] += p["exact"]
    if not p["exact"] and "-v" in sys.argv:
        items = [(i["amount"], i["item"], (i.get("split") or {}).get("people")) for i in (p["pred"] or {}).get("items", [])]
        print(f"  [{k}] {p['text']!r} -> {items}")
for k in tot:
    print(f"{k:12} {ok[k]}/{tot[k]}")
