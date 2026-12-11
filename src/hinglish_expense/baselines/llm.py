"""Prompted LLM extractor: any local GGUF model behind llama-server, no training.

Used two ways:
* as a **few-shot baseline** (phase 2): how well does a model do with only
  instructions and a handful of examples? Fine-tuning must beat this;
* as a **draft labeller** (D23): writes draft gold labels that a human reviews.

Constrained decoding: the request carries the JSON schema of ``Extraction``, and
llama-server turns it into a grammar, so the model can only emit tokens that keep
the output valid JSON of the right shape. That guarantees valid *structure*;
whether the spans are really in the message is still checked (grounding).

    llama-server -m ~/fieldmind-build/gguf/Qwen2.5-14B-Instruct-Q4_0-pure-embq8.gguf --port 8088 -c 8192 -ngl 99 --parallel 2 &
    uv run python -m hinglish_expense.baselines.llm draft --source wild --model qwen2.5-14b
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import ValidationError

from ..schema import Category, Extraction

URL = "http://127.0.0.1:8088"

SYSTEM = f"""You extract expenses from short messages written in Hinglish (Hindi-English mix, Roman script) or English, as people type them into an expense tracker or a chat.

Return JSON with:
- is_expense: true only if the message logs money the writer (or their group) actually paid. false for: loans given or taken, money received, refunds, cashback, salary, prices without a purchase, questions, plans to pay later, other people's spending, and messages with no amount.
- items: one entry per thing paid for (empty if is_expense is false).

For each item, copy text EXACTLY as written in the message (same spelling, same case), never translate or compute:
- amount: just the number words, without currency ("250", "dedh sau", "2.5k", "1,200"). Leave out Rs, rs., ₹, rupees, /-.
- item: what was paid for, as written ("petrol", "chai", "auto").
- category: one of {", ".join(c.value for c in Category)}.
- date: the words giving the date ("kal", "parso", "5 tareekh", "monday") or null if none. A date said once applies to every item.
- split: only if the bill was shared. people = the words giving the number of people ("4", "teen"); includes_me = true if that number includes the writer ("4 logo me" -> true; "3 dosto ke saath" -> false, it is the writer plus 3). "aadha aadha"/"half" -> people "aadha aadha", includes_me true.
If the amount is corrected ("500 nahi 450"), use the final one. For a range ("250-300") copy the whole range as the amount."""

EXAMPLES = [
    ("kal 250 ka petrol dala aur 80 ki chai", {"is_expense": True, "items": [
        {"amount": "250", "item": "petrol", "category": "fuel", "date": "kal", "split": None},
        {"amount": "80", "item": "chai", "category": "food", "date": "kal", "split": None}]}),
    ("Dinner 2.4k, 4 logo me split", {"is_expense": True, "items": [
        {"amount": "2.4k", "item": "Dinner", "category": "food", "date": None,
         "split": {"people": "4", "includes_me": True}}]}),
    ("Rahul ko 500 udhaar diye", {"is_expense": False, "items": []}),
    ("paid rs 1,200 for electricity bill on 5th", {"is_expense": True, "items": [
        {"amount": "1,200", "item": "electricity bill", "category": "bills", "date": "5th", "split": None}]}),
    ("recharge kitne ka hai?", {"is_expense": False, "items": []}),
    ("parso dedh sau ka auto, teen dosto ke saath", {"is_expense": True, "items": [
        {"amount": "dedh sau", "item": "auto", "category": "transport", "date": "parso",
         "split": {"people": "teen", "includes_me": False}}]}),
]

SCHEMA = Extraction.model_json_schema()


def messages(text: str, shots: int = len(EXAMPLES)) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for t, out in EXAMPLES[:shots]:
        msgs += [{"role": "user", "content": t}, {"role": "assistant", "content": json.dumps(out)}]
    return msgs + [{"role": "user", "content": text}]


# Qwen3's documented settings for non-thinking mode (its model card warns against greedy
# decoding, which makes it loop). Needs llama-server --jinja so the chat template sees the flag.
# A fixed seed keeps the sampled runs repeatable.
QWEN3_RECOMMENDED = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 1.5,
                     "seed": 0, "chat_template_kwargs": {"enable_thinking": False}}


class LLMExtractor:
    def __init__(self, name: str = "llm", url: str = URL, shots: int = len(EXAMPLES), timeout: int = 300):
        self.name, self.url, self.shots, self.timeout = name, url, shots, timeout
        # "llm:qwen3-1.7b+rec" -> the model vendor's recommended sampling instead of greedy
        self.sampling = QWEN3_RECOMMENDED if name.endswith("+rec") else {"temperature": 0}
        # "llm:qwen3-1.7b+ft": a LoRA fine-tuned model. It is prompted exactly as in training:
        # the short system prompt, no examples, thinking off (llama-server --jinja).
        self.finetuned = name.endswith("+ft")
        if self.finetuned:
            self.shots = 0
            self.sampling = {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}

    def raw(self, text: str) -> str:
        if self.finetuned:
            from ..train.prepare import chat
            msgs = chat(text)
        else:
            msgs = messages(text, self.shots)
        body = {"messages": msgs, **self.sampling, "max_tokens": 600,
                "response_format": {"type": "json_schema", "json_schema": {"name": "extraction", "schema": SCHEMA}}}
        req = urllib.request.Request(f"{self.url}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    def extract(self, text: str) -> Extraction:
        """Raises ValueError on output that is not a valid Extraction (the harness counts it as invalid)."""
        try:
            return Extraction.model_validate_json(self.raw(text))
        except ValidationError as e:
            raise ValueError(f"invalid model output: {e.error_count()} error(s)") from e


def draft(source: str, model: str, url: str = URL, workers: int = 2) -> Path:
    """Write draft labels for every message of a labelling source; resumable. Prints counts only."""
    from ..label import SOURCES, read_jsonl
    raw_path, labeled_path = SOURCES[source]
    out = labeled_path.with_name(labeled_path.stem.replace("_labeled", "") + "_drafts.jsonl")
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in read_jsonl(raw_path) if r["id"] not in done]
    ex = LLMExtractor(model, url)
    t0 = time.time()

    def one(r: dict) -> dict:
        try:
            return {"id": r["id"], "model": model, "draft": ex.extract(r["text"]).model_dump(mode="json")}
        except Exception as e:                                  # keep going; reviewer labels it by hand
            return {"id": r["id"], "model": model, "draft": None, "error": type(e).__name__}

    with out.open("a") as f, ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f} s/msg", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.baselines.llm")
    p.add_argument("cmd", choices=["draft", "try"])
    p.add_argument("--source", default="wild")
    p.add_argument("--model", default="qwen2.5-14b", help="name recorded with each draft")
    p.add_argument("--url", default=URL)
    p.add_argument("--text", help="for 'try': one message to extract")
    a = p.parse_args(argv)
    if a.cmd == "try":
        print(LLMExtractor(a.model, a.url).extract(a.text).model_dump_json(indent=1))
    else:
        out = draft(a.source, a.model, a.url)
        rows = [json.loads(l) for l in out.read_text().splitlines() if l]
        print(f"{len(rows)} drafts -> {out}; failed: {sum(r['draft'] is None for r in rows)}; "
              f"expense: {sum(bool(r['draft'] and r['draft']['is_expense']) for r in rows)}")


if __name__ == "__main__":
    main()
