"""Demo: type a Hinglish/English message, get expense records.

The fine-tuned model only copies spans; the project's resolver turns them into amounts and dates.
"""

import datetime as dt
import json
import os
import time
import urllib.request

import gradio as gr

from hinglish_expense.baselines.llm import LLMExtractor
from hinglish_expense.grounding import ungrounded_spans
from hinglish_expense.resolve import resolve

URL = "http://127.0.0.1:8088"
HARDWARE = os.environ.get("HARDWARE", "CPU")  # shown next to the timing
extractor = LLMExtractor("llm:llama3.2-3b-v2+ft", URL, timeout=120)

EXAMPLES = [
    "250 ka petrol dala aaj, 80 chai",
    "kal raat dinner 1.2k, 4 logo mein split",
    "parso uber 340",
    "dedh hazaar ki shoes li pichle somvar",
    "Rahul ne 500 diye mujhe",
    "kitne ka hai ye phone?",
    "paid 450 for movie tickets with 2 friends",
]


def wait_for_server(seconds: int = 300) -> None:
    for _ in range(seconds):
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)


def money(d) -> str:
    return f"₹{d:,.0f}" if d == d.to_integral_value() else f"₹{d:,.2f}"


def run(text: str, sent_on: str):
    text = (text or "").strip()
    if not text:
        return "Type a message first.", [], "{}"
    try:
        ref = dt.date.fromisoformat(sent_on) if sent_on else dt.date.today()
    except ValueError:
        return "Date must look like 2026-12-12.", [], "{}"
    start = time.perf_counter()
    try:
        ext = extractor.extract(text)
    except Exception as e:  # invalid output or server not ready
        return f"Model error: {e}", [], "{}"
    ms = (time.perf_counter() - start) * 1000
    res = resolve(ext, ref)
    rows = [[money(e.amount), money(e.my_share), e.item, e.category.value,
             e.date.strftime("%a %d %b %Y"), ", ".join(e.flags)] for e in res.expenses]
    if not ext.is_expense:
        verdict = "Not an expense (nothing the writer paid for)."
    else:
        verdict = f"{len(rows)} expense(s)."
    if res.failed:
        verdict += f" {len(res.failed)} item(s) need checking: amount not understood."
    bad = ungrounded_spans(text, ext)
    if bad:
        verdict += f" Warning: spans not found in the message: {bad}."
    verdict += f"  ({ms:.0f} ms, {HARDWARE})"
    return verdict, rows, json.dumps(json.loads(ext.model_dump_json(exclude_none=True)), indent=1)


with gr.Blocks(title="Hinglish expense extractor") as demo:
    gr.Markdown(
        "# Hinglish expense extractor\n"
        "Write an expense the way you'd text a friend. A fine-tuned **Llama-3.2-3B** copies out the "
        "spans (amount, item, date words, split); plain code turns them into numbers and dates. "
        "[Code & results](https://github.com/Gagan-453/hinglish-expense-extractor) · "
        "[Model](https://huggingface.co/Gagan-453/Llama-3.2-3B-hinglish-expense-GGUF)")
    with gr.Row():
        msg = gr.Textbox(label="Message", placeholder="kal 250 ka petrol, 80 chai", scale=4)
        sent = gr.Textbox(label="Sent on (YYYY-MM-DD)", value=dt.date.today().isoformat(), scale=1)
    go = gr.Button("Extract", variant="primary")
    verdict = gr.Markdown()
    table = gr.Dataframe(headers=["amount", "my share", "item", "category", "date", "flags"],
                         label="Records", interactive=False)
    with gr.Accordion("What the model wrote (spans only)", open=False):
        raw = gr.Code(language="json")
    gr.Examples(EXAMPLES, inputs=msg)
    go.click(run, [msg, sent], [verdict, table, raw])
    msg.submit(run, [msg, sent], [verdict, table, raw])

if __name__ == "__main__":
    wait_for_server()
    demo.launch(server_name="0.0.0.0", server_port=7860)
