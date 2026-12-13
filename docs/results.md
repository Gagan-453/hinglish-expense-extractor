# Results so far

Task: turn a casual Hinglish/English message ("kal 250 ka petrol dala, 1.2k dinner split 3") into
expense records. The model only copies spans (amount text, item, date phrase, split phrase) and picks
a category and whether it is an expense at all; deterministic code turns the spans into numbers and dates.

All numbers below are on the **real set**: 89 of my own WhatsApp messages that mention money, labelled
under `docs/annotation_guidelines.md` (v0.2). The set is private and never used for training. Only
aggregate numbers are reported.

## Headline

| extractor | how | exact match [95% CI] | is it an expense? | item span | p50 latency* |
|---|---|---|---|---|---|
| rules | regex + lexicon | 0.29 [0.20–0.38] | 0.42 | 0.48 | <1 ms |
| Qwen3-1.7B | 6-shot prompt (`+rec` sampling) | 0.52 [0.40–0.62] | 0.70 | 0.57 | 607 ms (p95 1.3 s) |
| Llama-3.2-3B | 6-shot prompt | 0.56 [0.46–0.67] | 0.67 | 0.65 | 479 ms (p95 1.4 s) |
| Llama-3.1-8B | 6-shot prompt | 0.80 [0.71–0.88] | 0.87 | 0.74 | 624 ms (p95 2.8 s) |
| Qwen3-1.7B + LoRA | data v1, Colab | 0.74 [0.65–0.83] | 0.84 | 0.57 | 222 ms (p95 1.3 s) |
| Qwen3-1.7B + LoRA | data v1, MLX (replica) | 0.75 [0.66–0.84] | 0.85 | 0.57 | 201 ms (p95 1.0 s) |
| Qwen3-1.7B + LoRA | data v2, MLX | 0.75 [0.65–0.83] | 0.83 | 0.78 | 205 ms (p95 0.9 s) |
| **Llama-3.2-3B + LoRA** | **data v2, MLX** | **0.82 [0.74–0.90]** | **0.88** | **0.83** | **245 ms (p95 1.0 s)** |

\*Latency: one message at a time on an Apple M5 laptop GPU (llama.cpp, Metal), measured back to back
with nothing else running (`scripts/bench_latency.sh`). Qwen2.5-14B is not listed: it drafted the
real labels, so scoring it there would be marking its own homework (D23).

## Serving checks (Llama-3.2-3B + LoRA)

| variant | exact match | is it an expense? | p50 | p95 | file size |
|---|---|---|---|---|---|
| Q8_0, laptop GPU | 0.82 | 0.89 | 354 ms | 1.6 s | 3.4 GB |
| Q4_0, laptop GPU | 0.82 | 0.88 | 245 ms | 1.0 s | 2.0 GB |
| Q4_0, CPU only (4 threads) | 0.82 | 0.88 | 419 ms | 2.5 s | 2.0 GB |

4-bit quantisation costs nothing measurable here (same exact-match score; the expense decision differs on one message), and
the CPU-only speed is usable for a chat app. A free 2-vCPU cloud host will be slower than these 4
laptop cores; that is the next thing to measure (phase 5).

## Paired comparisons (same 89 messages, bootstrap of the difference)

| A vs B | A − B exact match | 95% CI | verdict |
|---|---|---|---|
| Llama-3B + LoRA vs Llama-3B prompted | +0.26 | [+0.15, +0.38] | fine-tuning clearly helps |
| Llama-3B + LoRA vs Llama-8B prompted | +0.02 | [−0.08, +0.12] | on par, at 3/8 the size |
| Llama-3B + LoRA vs Qwen-1.7B + LoRA (v2) | +0.07 | [−0.01, +0.15] | probably better, not proven |
| Qwen-1.7B + LoRA (v2) vs Qwen-1.7B prompted | +0.24 | [+0.12, +0.35] | fine-tuning clearly helps |
| Qwen-1.7B data v2 vs v1 (both MLX) | +0.00 | [−0.07, +0.08] | same exact match; v2 fixes item spans (0.57 → 0.78) but loses as many elsewhere (6 gained, 6 lost) |
| Qwen-1.7B v1: MLX vs Colab | +0.01 | [−0.06, +0.08] | trainer makes no difference |

Why the fine-tuned models are 2–3× faster than the same model prompted: they need no six worked
examples in the prompt, so each call reads far fewer prompt tokens.

## What the story is

1. **Rules are not enough.** They score 0.94 on template data (which shares their lexicon) and 0.29 on
   real messages. Real text is messier than any template.
2. **Small prompted models are weak; size helps.** 0.6–3B models with six examples score 0.13–0.56;
   the 8B scores 0.80.
3. **Fine-tuning a small model on synthetic data closes the gap.** Training data is fully synthetic
   (templates + messages written by a local 14B model around labels fixed in advance), checked for
   overlap with the real set (no leaks). The 3B goes from 0.56 to 0.82 and matches the 8B.
4. **Targeted data fixes move the targeted field, not automatically the headline.** The first
   fine-tune's weak spot was item spans (0.57): real messages say "scooty and petrol" or "ola cab"
   under one amount. Data v2 added such items; item accuracy went 0.57 → 0.78 on Qwen, but Qwen's
   exact match stayed at 0.75 (it lost as many messages elsewhere). Retraining v1 with MLX gave the
   same 0.75 as Colab, so the training tool is not the reason. The bigger jump came from the larger
   base model (Llama-3B on v2: 0.82, items 0.83).
5. **Synthetic test sets stop being useful.** Fine-tuned models score 0.998–1.0 on held-out synthetic
   data; only the real set separates them (D27).

## Data v3: fixing what a probe set finds can hurt real accuracy

The v2 model's dev-split errors were too few to study (4 of 31), so weak spots were looked for
with a 65-message **probe set** written by Claude (`data/probes/`, kept out of training). It
found two gaps the training data never showed: a split item next to other items (0/10 right)
and own spend mixed with someone else's money (1/8). Data v3 added both patterns.

| Llama-3.2-3B + LoRA | probes | real, all 89 | real, locked test (58) |
|---|---|---|---|
| data v2 | 0.71 | **0.82** | **0.79** |
| data v3 | **0.91** (splits 10/10, mixed 5/8) | 0.75 | 0.72 |
| data v3a (split fix only) | 0.82 (splits 10/10, mixed 1/8) | **0.84** | **0.83** |
| data v3b (v3a + 5% mixed, clear kinds only) | **0.85** (splits 10/10, mixed 5/8) | 0.78 | 0.74 |

v3 vs v2 on real messages: −0.07 (CI −0.15 to +0.01); 4 messages gained, 10 lost, more errors of
every type. The probes measured what was added, so they improved by construction; the real
messages did not.

The ablation v3a keeps only the split fix and drops the mixed messages. It fixes the split probes
(10/10) and does not hurt real accuracy: 0.84 vs v2's 0.82 overall (4 gained, 2 lost), 0.83 vs
0.79 on the locked test split, equal on dev. So the **mixed messages were what hurt**: teaching
"ignore the other person's money inside a spend message" made the model drop real spends too.
The gain over v2 is within noise (CI −0.08 to +0.03), so the claim is "fixes splits at no cost",
not "more accurate". **v3a is now the served model** (D32); mixed messages stay an open gap.

A gentler retry, v3b, added mixed messages to only 5% of template messages (not 12%), and only the
clearest "not mine" kinds (someone else paid, money received, a loan). It still learned the probe
pattern (mixed 1/8 → 5/8) and still lost on real messages: 0.78 vs v3a's 0.84 (10 lost, 4 gained;
CI −0.01 to +0.15), with false alarms up from 6 to 11. Even a small dose of this synthetic pattern
makes the model worse at deciding what counts as the writer's spend in real chats. The likely reason:
the template clauses ("Rahul ne 500 diye") are cleaner than real mixed messages, so the model learns
a surface cue that fires on real messages where it shouldn't. Each version is one training run, so
part of the gap could be run-to-run noise. Fixing mixed messages needs more realistic training text
(e.g. the label-first LLM writer), not more templates. v3a stays served (D33).

## Remaining errors (Llama-3B + LoRA, 16 of 89 wrong)

- 8 false alarms: messages that talk about money but aren't the writer's spend (someone else's
  payment, a price discussion, a plan). This is the largest error type for every model, including
  the 8B; only 3 of these are shared by all the strong models, so some may be label ambiguity.
- 3 missed expenses.
- A pattern seen in spot checks on made-up messages: a second item after a split item can be
  dropped ("dinner 1.2k, 4 logo mein split. aur 80 ki chai" → only the dinner). Cause found in
  the data: of 2,443 multi-item training examples, none has a split item followed by an unsplit
  one. Fixed in data v3a (split probes 10/10).
- 5 right decision, wrong details (mostly item boundaries and category).

## Caveats

- **n = 89.** Confidence intervals are ±8–10 points; differences under ~0.1 are not proven.
- **Labels were model-drafted then reviewed** by me (D23), with planted wrong drafts to measure
  attention. Anchoring bias toward the drafting model's style is possible.
- **Training data has some label noise**: the LLM-written part (~25% of v1) passed automatic checks,
  but a spot check suggests a few percent of labels are debatable.
- **Single training run per setting** (seed 13); the Colab-vs-MLX pair (0.74 / 0.75) suggests
  run-to-run noise of about ±0.01–0.02 here, but that is one pair.
- **Second real set pending**: 300 public Hinglish tweets (HingCorpus/PHINC) that look like spending
  are drafted and waiting for review (`label --source found --review`); spans only, no dates.
