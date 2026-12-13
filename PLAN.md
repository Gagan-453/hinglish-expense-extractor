# Hinglish Expense Extractor — Project Plan

Users log expenses in casual Hinglish ("kal 250 ka petrol, aur 80 chai pe").
A small open-source LLM, fine-tuned by us, turns each message into structured
expense records. The ML pipeline and its evaluation are the product; the app
comes last.

> New to a term? Every bit of jargon used here is explained in
> [docs/concepts.md](docs/concepts.md), which also describes how the code fits together.

---

## Agreed constraints (2026-12-10)

| Topic | Decision |
|---|---|
| Budget | **Zero cost.** Free Colab/Kaggle GPUs, laptop (Apple M5, 24 GB), free API tiers only. |
| Language | Romanised Hinglish only (no Devanagari) for v1. |
| Currency | INR only. |
| Model scope | Log expenses + say "this is not an expense". Queries ("kitna kharcha hua?") are handled by the app UI, not the model. |
| Splits | Equal splits; we only record *my share*. No who-owes-whom ledger. |
| Test set | Written by humans (user + 3–5 friends), ~300 messages, never used for training. Claude does not write test messages. |
| Publishing | Public GitHub repo; dataset + model on Hugging Face Hub. Base-model licence must allow this. |

## Core principle: the model reads, code calculates

The model only **extracts** — it copies the relevant pieces of text (spans) out of
the message and picks a category. Deterministic, unit-tested code **resolves**
those spans into numbers and dates:

```
"kal dedh sau ka petrol"  ──model──▶  {amount: "dedh sau", item: "petrol", category: fuel, date: "kal"}
                          ──code───▶  {amount: 150.00, item: "petrol", category: fuel, date: 2026-12-09}
```

The dividing line: anything that requires *understanding language* (which number
belongs to which item, how far "kal" reaches, what category it is) → model.
Anything that is a *fixed function* of the extracted text (number words,
calendar arithmetic, division) → code.

---

## Phases

Status legend: ⬜ not started · 🟨 in progress · ✅ done

### Phase 0 — Setup ✅
- `uv` project, Python 3.12, pytest, git repo.

### Phase 1 — Schema, resolver, test set 🟨
Goal: decide *exactly* what correct output looks like, and build the
deterministic half of the system.
- [x] Output schema (`schema.py`): the model's output (`Extraction`) and the final record (`Expense`).
- [x] Resolver: number words, relative dates, splits, with unit tests.
- [x] Grounding check: verify every extracted span really occurs in the message.
- [x] Annotation guidelines draft (v0.1) (`docs/annotation_guidelines.md`).
- [x] Collection kit: 49 plain-English scenarios with hidden tags (`data/collection/`), contributor instructions, per-contributor shuffled sheets, ingest + stats CLI (`collect.py`).
- [ ] **You:** send sheets to 5–6 people + do one yourself; ingest replies.
- [x] Labelling CLI (`label.py`): no pre-fill, grounding-checked spans, resolver output confirmed or corrected, resumable; `split` (hash-based, stable) and `check` (resolver regression test).
- [ ] Collect ~300 messages → label → split ~100 dev / ~200 test (test is locked).

### Phase 1b — Real-chat data (private, local only)
Exported WhatsApp chats about money, mined with `whatsapp.py`. Never committed,
never used for training, never sent to an external API.
- [x] Importer: parse Android/iOS exports, keep money messages, pseudonymise names/numbers/handles.
- [x] Report: style statistics (for phase-3 calibration) + amount phrases the resolver can't parse.
- [ ] **You:** export chats into `data/private/whatsapp/`, run `import` and `report`.
- [ ] Fix resolver gaps the report reveals.
- [ ] Later: label ~100–150 expense-describing messages as a private "in-the-wild" eval set,
      evaluated with local models only; report aggregate scores.

### Phase 1c — Public data (replaces most of the friend collection)
Human-written public text, used to measure and calibrate, and as a pool for a
"found-data" test set that you label (no one has to write messages).
- [x] Spelling variants from Google Dakshina (CC BY-SA): resolver now reads 97.6% of annotator spellings.
- [x] Noise model from 56M real tokens (PHINC, CMU DoG, HingCorpus sample): spelling distributions + typo channel.
- [x] Corpus miner: regex stage 1 (money/spend candidates) over PHINC, CMU DoG, HingCorpus.
- [x] Local-LLM stage 2 (Qwen2.5-7B via llama-server, zero cost): P(spend) per candidate.
- [ ] Full HingCorpus run (downloading), LLM-score a 10k random sample, keep P >= 0.9.
- [ ] Label ~300 found messages (dev/test) with `label.py`; hand-check rejected samples for recall.

### Phase 3 (started early) — Synthetic data
- [x] Template generator v0: measured amount formats, noise and casing; labels verified by round-trip through the resolver.

### Phase 2 — Evaluation harness + baselines
Goal: know the floor and the ceiling before training anything.
- [x] Matching predicted records to gold records; metrics with bootstrap confidence intervals.
- Baselines, all behind the same `Extractor` interface:
  1. [x] Rule-based (regex + lexicons). Synthetic: 0.943 exact match on seed 1 (held out), 0.978 on seed 2 (tuned on).
  2. [x] Small open models, few-shot prompted, run locally (candidates for fine-tuning). Real set (n=89): best small is Llama-3.2-3B 0.56, Qwen3-1.7B 0.52; 1B models 0.13–0.25.
  3. [x] Large model, local: Llama-3.1-8B 0.80 on the real set; Qwen2.5-14B 0.80 on synthetic (not ranked on real: it drafted those labels, D23). Free-tier API model: still open.
- Leaderboard (`results/leaderboard.md`).
- **Error analysis on dev** → list of phenomena the training data must cover.

### Phase 3 — Synthetic training data
- Template generator using lexicons (labels correct by construction).
- [x] Template v1: hard negatives (requests, prices, plans, others paying, loans, received), English clauses.
- [x] LLM-written messages using a local model, kept only if they pass validation (grounding + resolvable + no extra amounts/dates).
- Leakage check against the human test set (n-gram overlap).
- Dataset card.

### Phase 4 — Fine-tuning
- [x] LoRA on Colab T4 (`notebooks/finetune_lora.ipynb`, transformers + peft). Qwen3-1.7B on sft_v1:
  real 0.74 (CI 0.65–0.83) vs 0.52 prompted and 0.80 for Llama-3.1-8B; synthetic 0.998 (saturated, D27).
- [x] Error analysis (aggregates only on the private set): "is it an expense?" now on par with the 8B
  (11 false alarms vs 10); main gap is item spans (0.57 vs 0.74): real items are often multi-word or
  several things under one amount, which v1 data barely had → data v2 (D26).
- [x] Same recipe locally with MLX on Apple Silicon (`scripts/train_mlx.sh`, D28).
- [x] Data v2 (compound/qualified items). Qwen3-1.7B (MLX): real 0.75; item spans 0.57 → 0.78.
  An MLX replica of v1 also scores 0.75 (Colab 0.74): the trainer is not a confound, and v2's item
  gains were offset by losses elsewhere on Qwen (exact match unchanged).
- [x] Clean latency benchmark (`scripts/bench_latency.sh`, `results/latency.txt`).
- [x] Llama-3.2-3B on data v2 (MLX, Q4_0): real **0.82** (CI 0.74–0.90) vs 0.56 prompted (paired +0.26,
  CI +0.15–+0.38) and 0.80 for the prompted 8B (paired +0.02, CI −0.08–+0.12: on par at 3/8 the size).
  Picked as the model to serve (D29). Results write-up: `docs/results.md`.
- [x] Data v3 (multi-item splits + mixed own/other money): fixed the probes, hurt real data (D31).
- [x] Ablation v3a (split fix only): no real-set cost, now served (D32). Mixed messages still open.
- [x] Data v3b (gentler template mixed messages): fixed probes, hurt real data again (D33).
- Pick the base model using the phase-2 few-shot results.
- Ablations: training-set size, model size, template vs LLM-generated data mix, constrained decoding on/off.
- Error analysis on dev; one final run on test.

### Phase 5 — Serving
- [x] Merge the LoRA adapter, convert to GGUF, quantise (Q8/Q4), serve with llama.cpp on CPU.
- [x] Quantisation loss: none measurable (Llama-3B+LoRA Q4 0.82 = Q8 0.82). CPU-only (4 threads) p50 419 ms.
- Measure the accuracy lost to quantisation, p50/p95 latency, and cost per 1k messages.
- [x] Model on HF Hub: `Gagan-453/Llama-3.2-3B-hinglish-expense-GGUF` (Q4_0 + adapter, Llama licence).
- [x] Demo app (`space/`: llama-server + project extractor, Gradio, Docker); GIF in README.
- Deploy on a free tier: HF Docker/Gradio Spaces now need PRO (tried 2026-12-12), so not free.
  Open option: Oracle Cloud Always Free ARM VM.

### Phase 6 — App
- [x] Bot (`docs/bot.md`): WhatsApp Cloud API webhook + Telegram, SQLite store, today/week/month/undo/export.
- FastAPI + SQLite backend, simple polished web UI, Telegram bot.
- Items with resolver flags (e.g. an unclear date) are shown for confirmation.

### Phase 7 — Write-up
- README with the results table, failure analysis, and cost/latency comparison.
- Model card and dataset card on HF Hub.

---

## Decision log

| # | Decision | Why |
|---|---|---|
| D1 | Model outputs verbatim spans, not normalised values | Hallucinations become checkable (a span must exist in the input); model errors and resolver errors can be measured separately; copying is easier than arithmetic for small models. |
| D2 | Category is a fixed list (enum), not a span | Choosing a category is classification (language understanding), so the model does it, but from a closed set we can score. |
| D3 | JSON field order: `amount, item, category, date, split` | The model generates left to right; it writes the item before choosing the category, so the category can depend on it. |
| D4 | "kal"/"parso" resolve to the **past** | In Hindi both words mean ±1/±2 days. Expenses are logged after they happen. This is a documented convention in code, not something the model guesses. |
| D5 | Resolver never guesses silently; it returns `flags` | The app can ask the user to confirm instead of saving wrong data. |
| D6 | Split = `{people: span, includes_me: bool}` | "4 log" (4 people including me) and "teen dosto ke saath" (me + 3 friends) need different arithmetic. Telling them apart is language understanding (model); the division is code. |
| D7 | Every backend implements one `Extractor` interface | Rules, API models, and the fine-tuned model are evaluated by exactly the same harness. |
| D8 | Money as `Decimal`, not `float` | `0.1 + 0.2 != 0.3` in floats; money must be exact. |
| D9 | Python 3.12 pinned | The ML ecosystem lags behind the newest Python. |
| D10 | Test prompts are plain-English situations; no Hinglish examples shown to contributors | Examples prime people to copy our phrasing, which would make the test set easier and less realistic. |
| D11 | Hidden scenario tags stored with every message | Enables sliced evaluation (accuracy per phenomenon) without telling contributors what we're testing. |
| D12 | Test messages stored exactly as written | Cleaning inputs would make the test easier than real usage. |
| D15 | Labelling tool never pre-fills answers (partly superseded by D23) | Pre-filled suggestions cause anchoring bias: annotators accept near-misses, so gold labels drift toward the suggesting system's errors. |
| D16 | Dev/test membership = hash of message id (1/3 dev) | Stable as data grows: a message never moves between dev and test, so dev examples we've studied can't leak into test. |
| D17 | Parser rejects adjacent plain numbers ("250-300", "250 300") | Ranges and lists used to be summed into a wrong amount; refusing lets the app ask instead. |
| D18 | Spelling variants are added to lexicons explicitly, not via a fuzzy fallback | A "loose" matcher raised recall but turned "be", "this", "phone" into numbers on real tweets. Precision beats recall for amounts. |
| D19 | Two-stage filtering: cheap regex for recall, local LLM for precision | Regex alone kept ratings, politics and ads; the LLM alone is too slow for 52.9M sentences. |
| D20 | LLM-scored candidates are a seeded random sample of stage-1 output | Random sampling keeps the pool representative; hand-checking rejected items estimates what the filter misses (selection bias). |
| D21 | Found public text can be a test set; generated text never can | Real, unprompted human writing tests generalisation; generated text shares the training data's assumptions. |
| D22 | Rule baseline tuned on synthetic seed 2 only; seed 1 is its held-out check | Tuning on what you score inflates the score (0.978 vs 0.943). Rules share the generator's lexicon, so synthetic scores flatter them; real data is the fair test. |
| D23 | Real messages may be labelled by reviewing local-LLM drafts (`label --review`) | Typing every span was too slow to get done. Trade-off: anchoring bias. Mitigations: ~1 in 8 drafts carries a planted wrong category (attention check, logged); every record stores `drafted_by`; the drafting model (Qwen2.5-14B) is not ranked on sets it drafted; the README states labels are model-drafted, human-verified. Drafting runs locally, so D14 holds. |
| D24 | Prompted baselines use greedy decoding, except a vendor-recommended variant (`+rec`) where the vendor says greedy breaks the model | Greedy is repeatable and is the default. Qwen3 loops under greedy (37% valid output, 10x slower); with its documented settings it is 100% valid. Both are reported so the comparison stays honest. |
| D25 | Training data v1: template v1 (40% non-expenses, mostly hard ones) + LLM-written messages (Qwen2.5-14B) whose labels are fixed before the text is written | Every baseline failed mainly on "is it an expense?". The writer only phrases a pre-chosen answer; code checks spans, extra amounts/dates and resolved values, and a second model call screens non-expenses. Prompts hold no real messages (D14, D21). |
| D26 | Data v2 adds multi-word items and several things under one amount (one item, span covering all, guidelines §2); a compound's category is its pricier part | The v1 fine-tuned model's main real-data error was cutting multi-word items short or splitting a shared amount into two items. "Pricier part" is a mechanical stand-in for "main part of the spend". |
| D27 | Synthetic scores no longer guide decisions; only the real set does | The fine-tuned model scores 0.998 on unseen synthetic data but 0.74 on real messages: the synthetic set is saturated and measures only how well a model fits our generators. |
| D28 | Local fine-tuning with MLX uses the notebook's recipe exactly (rank 16, alpha 32, all linear layers, 2 epochs, lr 2e-4 cosine, effective batch 16, prompt masked); the GGUF is quantised like the baseline file | Lets runs happen without Colab, and keeps "fine-tuned vs not" a comparison of training only, not of quantisation. |
| D29 | Serve Llama-3.2-3B + LoRA (data v2, Q4_0) | Best real-set score (0.82), on par with the prompted 8B at ~2.5× lower p50 latency (245 vs 624 ms, clean benchmark); 1.7B is not significantly worse (+0.07, CI −0.01–+0.15) and stays the fallback if a CPU-only host is too slow. |
| D30 | Weak spots are searched with a Claude-written probe set (`data/probes/`), never with the locked test split; probes are excluded from training by the leakage check | The dev split had only 4 errors to study; looking at test errors would tune to the exam. |
| D33 | Data v3b rejected: mixed probes 1/8 → 5/8 but real 0.84 → 0.78 (test 0.83 → 0.74); v3a stays served | Second time template mixed messages hurt real accuracy, even at 5% and only clear kinds. Next attempt, if any, uses LLM-written mixed messages. |
| D32 | Serve Llama-3B v3a (split fix only): probes 0.71 → 0.82, real 0.82 → 0.84, test split 0.79 → 0.83 | v3 vs v3a isolates the cause: the mixed own/other messages hurt, the split fix didn't. Gain over v2 is within noise; chosen because it fixes splits without a real-set cost. |
| D31 | Data v3 rejected: probes 0.71 → 0.91 but real 0.82 → 0.75 (test split 0.79 → 0.72); v2 stays served | Only the real set decides (D27). Ablation v3a (split fix without mixed messages) to find the cause. |
| D14 | Real chats: local-only, never trained on, never sent to free-tier APIs | They're friends' private messages: no consent for publication, free tiers may train on inputs, and a model can memorise training data. Using them only for evaluation also keeps them a fair test. |
| D13 | Phase-3 coverage comes from dev-set error analysis, not from copying the test scenario list | Building training templates straight from test scenarios would tailor the training data to the test set. |

## Local resources (reuse, don't re-download)

Models already on this machine (from the FieldMind project). Referenced by
path; never copied into this repo.
- `~/fieldmind-build/gguf/`: GGUF models for llama.cpp. Small candidates: Qwen3 0.6B/1.7B,
  Qwen2.5 0.5B/1.5B/3B, Llama 3.2 1B/3B, Gemma 3 1B, Gemma 2 2B, SmolLM2 1.7B,
  Granite 3.3 2B, OLMo-2 1B. Larger (free "big model" baseline / data generation):
  Qwen2.5-7B, Llama-3.1-8B, Qwen2.5-14B (Q4).
- `~/fieldmind-build/hf/`: full Hugging Face checkpoints (Qwen3-1.7B, Qwen2.5-0.5B, Llama 3.2 1B/3B, ...).
- `llama-server` (Homebrew) and `ollama` are installed.
