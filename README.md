# Hinglish expense extractor

Log expenses the way you'd text a friend, in Hinglish or English, and get clean records back.
A small open model (Llama-3.2-3B), fine-tuned with LoRA on synthetic data only, reads the message;
plain code works out the numbers and dates.

![Demo: three messages turned into expense records](docs/demo.gif)

| message (sent 12 Dec) | records |
|---|---|
| `250 ka petrol dala aaj, 80 chai` | ₹250 petrol · fuel · 12 Dec<br>₹80 chai · food · 12 Dec |
| `kal raat dinner 1.2k, 4 logo mein split` | ₹1,200 dinner · food · 11 Dec · **my share ₹300** |
| `parso uber 340` | ₹340 uber · transport · 10 Dec |
| `Rahul ne 500 diye mujhe` | *(not an expense: I received money)* |
| `kitne ka hai ye phone?` | *(not an expense: a question)* |

## Results

Scored on 89 real WhatsApp messages that mention money (private, never used for training).
"Exact match" = every record fully right, including "this is not an expense".

| model | exact match [95% CI] | p50 latency (M5 laptop) |
|---|---|---|
| rules (regex + lexicons) | 0.29 [0.20–0.38] | <1 ms |
| Llama-3.2-3B, 6-shot prompt | 0.56 [0.46–0.67] | 479 ms |
| Llama-3.1-8B, 6-shot prompt | 0.80 [0.71–0.88] | 624 ms |
| Qwen3-1.7B + LoRA | 0.75 [0.65–0.83] | 205 ms |
| **Llama-3.2-3B + LoRA (this project)** | **0.82 [0.74–0.90]** | **245 ms** |

- Fine-tuning lifts the 3B model by **+26 points** (paired bootstrap CI +15 to +38).
- It **matches the 8B model** given worked examples (+2, CI −8 to +12) at 3/8 the size and 2.5× the speed.
- 4-bit quantisation costs nothing measurable; on CPU only (4 threads) p50 is 419 ms.

Full write-up, paired comparisons and caveats: [docs/results.md](docs/results.md).

## How it works

```
"kal raat dinner 1.2k, 4 logo mein split"
        │
        ▼
┌──────────────────────────┐   copies spans out of the message, never computes:
│  fine-tuned LLM (3B)     │   {amount: "1.2k", item: "dinner", category: food,
│  JSON-schema constrained │    date: "kal raat", split: {people: "4", includes_me: true}}
└──────────────────────────┘
        │   grounding check: every span must really occur in the message
        ▼
┌──────────────────────────┐   "1.2k" → 1200, "kal raat" → 11 Dec,
│  deterministic resolver  │   1200 ÷ 4 → my share 300
└──────────────────────────┘   anything unclear → a flag, not a guess
```

Why split it this way: small models are bad at arithmetic and calendars but good at reading.
Copying spans makes the model's output checkable (a span that isn't in the message is a
hallucination), and numbers like "saadhe teen sau" or "dedh hazaar" are handled by tested code.

## How it was built

1. **Test set first.** 89 of my own WhatsApp messages, labelled under written
   [guidelines](docs/annotation_guidelines.md) by reviewing model drafts, with planted wrong
   drafts to check I was actually reading. Kept local; only aggregate scores leave the laptop.
2. **Baselines.** A rule-based extractor, then 0.6B–14B open models given worked examples,
   all scored by one harness (exact match, per-field accuracy, bootstrap CIs, latency).
3. **Synthetic training data** (~8.4k examples, no real messages):
   - template messages from Hinglish lexicons, with hard negatives
     ("kitne ka hai?", "usne pay kiya", "kal bhejunga");
   - messages written by a local 14B model *around labels fixed in advance*, kept only if every
     span is present and no stray amount or date sneaks in;
   - a leakage check (n-gram overlap) against the test set.
4. **Fine-tuning.** LoRA (rank 16, all linear layers, 2 epochs, prompt masked), first on a free
   Colab T4, then locally with MLX on Apple Silicon. A replica run showed the two trainers give
   the same result (0.74 vs 0.75).
5. **Error analysis → data fixes.** The first model missed multi-word items ("scooty and petrol");
   data v2 added them and item accuracy went 0.57 → 0.78.

Every decision and its reason is logged in [PLAN.md](PLAN.md); terms are explained in
[docs/concepts.md](docs/concepts.md).

## Known limitations

- **False alarms** are the main error: money talk that isn't my spending (someone else paying,
  plans, prices). 8 of the 16 remaining mistakes.
- A message that mixes my spend with someone else's money in one line is often logged whole or
  skipped whole (1 of 8 right on the probe set).
- The test set is small (n = 89, CIs ±8–10 points) and comes from one person's chats.

## Run it

```bash
uv sync
uv run pytest                      # 215 tests

# make a synthetic set (data files are generated, not committed)
uv run python -m hinglish_expense.datagen.generate --version v0 --seed 1

# score any extractor on a dataset
uv run python -m hinglish_expense.eval.run --extractor rules --data data/synthetic/template_v0_seed1.jsonl

# with a GGUF model served by llama.cpp on port 8088
llama-server -m model-Q4_0.gguf --jinja --port 8088
uv run python -m hinglish_expense.baselines.llm try --model "llama3.2-3b-v3a+ft" --text "250 ka petrol, 80 chai"
```

**Expense app** (log messages, see what the model copied, month totals by category and day, fix
categories, export CSV): `scripts/web.sh`, then open http://127.0.0.1:8000. **Import a chat**: upload
a WhatsApp export (.txt/.zip) or Telegram Desktop JSON, pick your name and a date range, and it finds
the expenses in your messages (dated from when each was sent) for you to tick and save. It runs on this machine
only and shares its database with the chat bot ([docs/bot.md](docs/bot.md): terminal, Telegram,
WhatsApp), so expenses sent from a phone show up in it.

![expense app](docs/webapp.png)

Single-message demo (the GIF above): start `llama-server` as above, then
`cd space && uv run --project .. --with gradio python app.py` and open http://localhost:7860.
`space/Dockerfile` packages the same thing for any Docker host. The model is on Hugging Face:
[Gagan-453/Llama-3.2-3B-hinglish-expense-GGUF](https://huggingface.co/Gagan-453/Llama-3.2-3B-hinglish-expense-GGUF).

Train locally (Apple Silicon): `scripts/train_mlx.sh <name> <hf_model_dir> data/train/mlx_v2 Q4_0`.
Train on Colab: [notebooks/finetune_lora.ipynb](notebooks/finetune_lora.ipynb).

## Repo map

```
src/hinglish_expense/
  schema.py, grounding.py   model output shape and the "is every span real?" check
  resolve/                  numbers ("dedh hazaar"), dates ("pichle somvar"), splits
  baselines/                rules and LLM extractors (prompted or fine-tuned, via llama-server)
  datagen/                  template generator and label-first LLM writer
  train/prepare.py          SFT files + leakage check
  eval/                     metrics, runs, leaderboard, paired comparison, error pages
  label.py                  review-based labelling tool with attention checks
  bot/                      chat bot (terminal, Telegram, WhatsApp Cloud API) + SQLite store
  web/                      local expense app (stdlib HTTP server + one HTML page)
scripts/                    baselines, MLX training, latency benchmark
docs/                       results, concepts, annotation guidelines
```
