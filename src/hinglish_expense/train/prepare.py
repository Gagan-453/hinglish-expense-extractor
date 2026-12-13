"""Pack synthetic data into a fine-tuning file: one (message -> gold JSON) chat example per line.

    uv run python -m hinglish_expense.train.prepare

Output: data/train/sft_v1.jsonl, each line {"id", "split": "train"|"val", "source", "kind",
"messages": [system, user, assistant]}. Upload this one file to the Colab notebook.

* The system prompt is SHORT (``FT_SYSTEM``): after fine-tuning the rules live in the
  weights, so a long prompt would only cost time. The fine-tuned extractor at
  evaluation uses exactly this prompt (baselines/llm.py, ``+ft`` models).
* The assistant answer is the gold ``Extraction`` as compact JSON, fields in schema
  order (D3: item before category).
* val = 5% by a hash of the id: a training-health check, NOT the real evaluation.
* Leakage check (D21): no training text may equal or nearly equal a real labelled
  message. Real texts are read locally and only counts are printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ..schema import Extraction

ROOT = Path(__file__).resolve().parents[3]
_SYN = ROOT / "data/synthetic"
VERSIONS = {
    "v1": [_SYN / "template_v1_seed11.jsonl", _SYN / "llm_write_v1_seed21.jsonl", _SYN / "template_v0_seed1.jsonl"],
    # v2 = v1 + multi-word and shared-amount items (the main item error of the v1 model on real data)
    "v2": [_SYN / "template_v1_seed11.jsonl", _SYN / "llm_write_v1_seed21.jsonl", _SYN / "template_v0_seed1.jsonl",
           _SYN / "template_v2_seed31.jsonl"],
    # v3 = v2 + splits on any item of a multi-item message, and own spend mixed with money that isn't
    # (both scored 0-1/10 on the probe set; neither pattern existed in v2)
    "v3": [_SYN / "template_v1_seed11.jsonl", _SYN / "llm_write_v1_seed21.jsonl", _SYN / "template_v0_seed1.jsonl",
           _SYN / "template_v2_seed31.jsonl", _SYN / "template_v3_seed41.jsonl"],
    # v3a = v3 without the mixed messages: v3 lost 0.07 on real data, this finds which half did it
    "v3a": [_SYN / "template_v1_seed11.jsonl", _SYN / "llm_write_v1_seed21.jsonl", _SYN / "template_v0_seed1.jsonl",
            _SYN / "template_v2_seed31.jsonl", _SYN / "template_v3a_seed41.jsonl"],
    # v3b = v3a's split fix + gentler mixed messages (5%, only other-paid / received / loan)
    "v3b": [_SYN / "template_v1_seed11.jsonl", _SYN / "llm_write_v1_seed21.jsonl", _SYN / "template_v0_seed1.jsonl",
            _SYN / "template_v2_seed31.jsonl", _SYN / "template_v3b_seed41.jsonl"],
}
SOURCES = VERSIONS["v1"]
# Never train on these: the real sets, plus the probe set (kept unseen so it stays a fair diagnostic)
REAL = [ROOT / "data/private/wild_labeled.jsonl", ROOT / "data/human/labeled.jsonl",
        ROOT / "data/probes/probes_v1.jsonl"]
OUT_DIR = ROOT / "data/train"
VAL_FRACTION = 0.05

FT_SYSTEM = ("Extract the expenses the writer paid for from this Hinglish/English message. "
             "Reply with JSON only: is_expense, and items with spans copied exactly from the message.")


def answer(gold: dict) -> str:
    return Extraction.model_validate(gold).model_dump_json()


def chat(text: str, gold: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": FT_SYSTEM}, {"role": "user", "content": text}]
    return msgs + ([{"role": "assistant", "content": answer(gold)}] if gold is not None else [])


def is_val(record_id: str) -> bool:
    return int(hashlib.sha256(f"sft-val:{record_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < VAL_FRACTION


def _norm(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def _shingles(t: str, n: int = 4) -> set[str]:
    w = _norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def leakage(train_texts: list[str], real_texts: list[str], threshold: float = 0.5) -> int:
    """How many real messages have a training text sharing >= threshold of their 4-word shingles."""
    index: dict[str, set[int]] = {}
    for i, t in enumerate(train_texts):
        for s in _shingles(t):
            index.setdefault(s, set()).add(i)
    hits = 0
    for t in real_texts:
        sh = _shingles(t)
        counts = Counter(i for s in sh for i in index.get(s, ()))
        if counts and max(counts.values()) / len(sh) >= threshold:
            hits += 1
    return hits


def build(sources: list[Path], real: list[Path], out: Path) -> Counter:
    stats: Counter = Counter()
    seen: set[str] = set()
    rows = []
    for path in sources:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = _norm(r["text"])
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            split = "val" if is_val(r["id"]) else "train"
            stats[f"{split}_{r.get('source', path.stem)}"] += 1
            stats[f"{split}_{'expense' if r['gold']['is_expense'] else 'not_expense'}"] += 1
            rows.append({"id": r["id"], "split": split, "source": r.get("source", path.stem),
                         "kind": r.get("kind", ""), "messages": chat(r["text"], r["gold"])})
    real_texts = [json.loads(l)["text"] for p in real if p.exists() for l in p.read_text().splitlines() if l]
    exact = sum(_norm(t) in seen for t in real_texts)
    near = leakage([r["messages"][1]["content"] for r in rows], real_texts)
    stats["leak_exact"], stats["leak_near"], stats["real_checked"] = exact, near, len(real_texts)
    if exact:
        raise SystemExit(f"{exact} real message(s) appear verbatim in training data: refusing to write")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return stats


LORA_YAML = """# Same LoRA recipe as the Colab notebook: rank 16, alpha 32 (scale 2), dropout 0.05, all linear projections.
lora_parameters:
  rank: 16
  scale: 2.0
  dropout: 0.05
  keys: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# 2 epochs = {n}*2/16 = {steps} optimizer steps (effective batch 16); 3% warmup, cosine decay.
lr_schedule:
  name: cosine_decay
  warmup: {warm}
  arguments: [2.0e-4, {decay}, 0.0]
"""


def write_mlx(sft: Path, out_dir: Path, epochs: int = 2, batch: int = 16) -> None:
    """MLX-LM wants train.jsonl / valid.jsonl of {"messages"} plus a config with the LR schedule."""
    rows = [json.loads(l) for l in sft.read_text().splitlines() if l]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", "train"), ("valid", "val")):
        part = [r for r in rows if r["split"] == split]
        (out_dir / f"{name}.jsonl").write_text("".join(json.dumps({"messages": r["messages"]}, ensure_ascii=False)
                                                       + "\n" for r in part))
    n = sum(r["split"] == "train" for r in rows)
    steps = n * epochs // batch
    warm = round(steps * 0.03)
    (out_dir / "lora.yaml").write_text(LORA_YAML.format(n=n, steps=steps, warm=warm, decay=steps - warm))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.train.prepare")
    p.add_argument("--version", default="v1", choices=list(VERSIONS))
    p.add_argument("--out", type=Path)
    p.add_argument("--mlx", type=Path, help="also write an MLX-LM training folder here")
    a = p.parse_args(argv)
    out = a.out or OUT_DIR / f"sft_{a.version}.jsonl"
    stats = build(VERSIONS[a.version], REAL, out)
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    for k, v in sorted(stats.items()):
        print(f"  {k:32} {v}")
    if a.mlx:
        write_mlx(out, a.mlx)
        print(f"wrote {a.mlx}/train.jsonl, valid.jsonl, lora.yaml")


if __name__ == "__main__":
    main()
