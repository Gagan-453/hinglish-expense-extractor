"""Find real money / spending messages in public Hinglish corpora.

Sources (raw files in data/external/, git-ignored):
  * PHINC       – 13.7k code-mixed tweets/posts           (CC BY 4.0)
  * CMU DoG     – Hinglish chat about movies               (CC BY-SA 3.0)
  * HingCorpus  – 52.9M Hinglish tweets (L3Cube)           (CC BY-NC-SA 4.0)

    uv run python -m hinglish_expense.datamine.corpus phinc cmu_dog
    uv run python -m hinglish_expense.datamine.corpus hingcorpus --limit 5000000

Each message is classified as
  * money – an amount plus money context (reuses the WhatsApp detector), or
  * spend – money AND a spending verb ("liya", "kharida", "diye", "paid", ...):
    the closest public analogue of a message to an expense bot.
Candidates go to data/external/derived/<source>_money.jsonl for review/labelling.
These are public posts, but @handles and URLs are still scrubbed.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from ..resolve.text import skeleton, tokens
from ..whatsapp import amount_runs, amount_spans, is_money

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT / "data" / "external"
DERIVED = EXT / "derived"

_HANDLE = re.compile(r"@\w+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)


def _set(words: str) -> set[str]:
    return {skeleton(w) for w in words.split()}


# Cues that mean spending wherever they appear near an amount.
STRONG_CUES = _set(
    "kharida kharide kharidi kharidna kharch kharcha kharche paid spent bought recharge recharged "
    "bill fees fee fare ticket tickets ordered dalwaya dalwaye bharwaya bharwaye chukaya rent kiraya")
# Everyday verbs ("ke liye" = for, "kar diya" = did, "lagta hai" = seems) that only
# signal spending right after an amount: "500 lage", "200 ka liya", "100 rs diye".
WEAK_VERBS = _set("liya liye li diye diya di lage laga lagi lagaye bhara bhare bhari pade pada gaye gaya gye gya")
FILLERS_AFTER_AMOUNT = _set("rs rupay rupaye rupees rupee rupaya ka ki ke ko me mein ke ki")
FIRST_PERSON = _set("maine mene mainey humne hamne hmne i my mera meri mere apna apne main mai")
STRONG_WINDOW, WEAK_WINDOW = 6, 3


def scrub(text: str) -> str:
    return _URL.sub("<URL>", _HANDLE.sub("@user", text)).strip()


def classify(text: str) -> str | None:
    """'spend' | 'money' | None. Spend = a spending cue close to an amount."""
    if not is_money(text):
        return None
    toks, spans = amount_spans(text)
    sks = [skeleton(t) for t in toks]
    for a, b in spans:
        near = sks[max(0, a - STRONG_WINDOW):b + STRONG_WINDOW]
        if any(w in STRONG_CUES for w in near):
            return "spend"
        after = [w for w in sks[b:b + WEAK_WINDOW + 2] if w not in FILLERS_AFTER_AMOUNT][:WEAK_WINDOW]
        if any(w in WEAK_VERBS for w in after):
            return "spend"
    return "money"


# ---------------------------------------------------------------- readers

def iter_phinc(path: Path = EXT / "phinc" / "PHINC.csv") -> Iterator[str]:
    import pandas as pd
    yield from pd.read_csv(path)["Sentence"].astype(str)


def iter_cmu_dog(folder: Path = EXT / "cmu_dog") -> Iterator[str]:
    import pandas as pd
    for f in sorted(folder.glob("*.parquet")):
        for t in pd.read_parquet(f)["translation"]:
            yield str(t["hi_en"])


def iter_hingcorpus(path: Path = EXT / "hingcorpus" / "L3Cube-HingCorpus_roman.tar.gz",
                    limit: int | None = None) -> Iterator[str]:
    """Stream sentences straight out of the .tar.gz without extracting it to disk."""
    try:
        yield from _iter_tar(path, limit)
    except (EOFError, tarfile.ReadError, zlib.error):
        print(f"(archive ended early: {path.name} is partial; using what was read)", flush=True)


def _iter_tar(path: Path, limit: int | None) -> Iterator[str]:
    n = 0
    with tarfile.open(path, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            for raw in iter(f.readline, b""):          # stream mode: no TextIOWrapper (not seekable)
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    yield line
                    n += 1
                    if limit and n >= limit:
                        return


READERS = {"phinc": iter_phinc, "cmu_dog": iter_cmu_dog, "hingcorpus": iter_hingcorpus}


def mine(source: str, limit: int | None = None, path: Path | None = None) -> dict:
    reader = READERS[source]
    if source == "hingcorpus":
        texts = reader(path, limit=limit) if path else reader(limit=limit)
    else:
        texts = reader()
    counts: Counter = Counter()
    seen: set[str] = set()
    out_path = DERIVED / f"{source}_money.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as out:
        for i, raw in enumerate(texts):
            counts["total"] += 1
            text = scrub(raw)                 # classify AFTER scrubbing: handles/URLs hold digits
            label = classify(text)
            if label is None:
                continue
            if text in seen:
                counts["duplicate"] += 1
                continue
            seen.add(text)
            counts[label] += 1
            fp = bool({skeleton(t) for t in tokens(text)} & FIRST_PERSON)
            counts[f"{label}_first_person"] += fp
            out.write(json.dumps({"id": f"{source}-{i}", "source": source, "class": label,
                                  "first_person": fp, "amounts": [" ".join(r) for r, _ in amount_runs(text)],
                                  "text": text}, ensure_ascii=False) + "\n")
    return dict(counts)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", choices=list(READERS))
    p.add_argument("--limit", type=int, help="max sentences to read (hingcorpus)")
    p.add_argument("--path", type=Path, help="alternative archive path (hingcorpus), e.g. a partial prefix")
    a = p.parse_args(argv)
    for s in a.sources:
        print(s, mine(s, a.limit, a.path))


if __name__ == "__main__":
    main()
