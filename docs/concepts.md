# Concepts and architecture

A guide to what we're building, the terms involved, and how the code is
organised. Updated as new concepts appear in later phases.

---

## 1. The big picture

```
 user message + timestamp
        │
        ▼
 ┌──────────────┐   Extraction (spans)   ┌──────────────┐   list[Expense]   ┌─────────┐
 │  Extractor   │ ─────────────────────▶ │   Resolver   │ ────────────────▶ │   App   │
 │ (the model)  │  "dedh sau", "kal"     │ (plain code) │   150.00, 9 Dec   │ / DB    │
 └──────────────┘                        └──────────────┘                   └─────────┘
        ▲                                        │
        │                               flags: ["date_unresolved"] → ask the user
  swappable: rules / API model /
  few-shot small model / fine-tuned model
```

- **Extractor**: anything that turns text into an `Extraction`. We'll build
  several (rule-based, prompted LLMs, our fine-tuned model). They are all
  interchangeable because they share one interface (a single method:
  `extract(text) -> Extraction`).
- **Resolver**: ordinary Python that turns spans into exact values. It is
  identical for every extractor, so comparisons between extractors are fair.
- **Evaluation harness**: runs any extractor over the labelled data and scores it.

---

## 2. Glossary

### Data and labelling
- **Span**: a piece of text copied exactly from the input. In "kal 250 ka petrol",
  `"250"` and `"petrol"` are spans.
- **Extraction vs resolution**: *extraction* = finding the right spans (language
  understanding). *Resolution* = turning spans into values ("dedh sau" → 150).
- **Schema**: the exact format the output must follow (field names, types, allowed values).
- **Gold label / ground truth**: the correct answer for an example, written by a human.
- **Annotation guidelines**: written rules for labelling ambiguous cases, so that
  every label follows the same convention. Without them, "accuracy" partly
  measures disagreement between labellers.
- **Synthetic data**: training examples we generate (from templates or with an
  LLM) instead of collecting from real users.
- **Train / dev / test split**:
  - *train*: what the model learns from (synthetic, in our case).
  - *dev* (development / validation set): what we look at while improving
    things: tuning prompts, reading errors, choosing hyperparameters.
  - *test*: looked at **rarely**, only to report final numbers. If you keep
    improving against the test set, you indirectly fit to it and the number
    stops meaning "how well does this work on new data".
- **Data leakage / contamination**: test examples (or near-copies) ending up
  in training data. This inflates scores. We check it with **n-gram overlap**
  (an n-gram is a run of n consecutive words; many shared 5-grams = suspiciously similar).
- **Distribution shift**: training data that looks different from real usage
  (e.g. templates are too clean). This is the main risk of synthetic data, and
  the reason the test set must be human-written.

- **Priming**: showing people (or a model) an example nudges them to imitate
  it. That's why contributors get plain-English situations, not sample messages.
- **Sliced evaluation**: reporting accuracy separately for subsets ("slices")
  of the test set, e.g. messages with splits vs without. One overall number
  hides where a model fails; slices show it.
- **Pseudonymisation**: replacing real names with ids (c1, c2…) so a
  published dataset can't be traced back to people.

- **In-the-wild evaluation**: testing on data that was not written for the
  test (our private WhatsApp messages), to see how a model copes with real,
  messy usage rather than with prompts we designed.
- **Calibrating synthetic data**: measuring properties of real text (length,
  digits vs number words, typo rate, Hindi/English mix) and making the
  generator match them, to reduce distribution shift.

- **Anchoring bias**: people adjust too little from a suggestion they're shown.
- **Pre-annotation (model-assisted labelling)**: a model drafts each label and a human confirms or fixes it. Much faster than labelling from scratch, but the labels lean towards the drafting model's answers (anchoring), so that model can't be fairly scored on them.
- **Attention check**: a deliberately planted mistake, used to measure whether the reviewer is really checking or just pressing Enter. The catch rate estimates how many real draft errors slip through.
- **Hard negative**: an example that looks like a positive but isn't, e.g. "Rahul ne 500 ka pizza liya" (an amount and an item, but the writer didn't pay). Models learn the boundary from these, not from easy negatives like "good morning".
- **Label-first generation**: pick the answer, then have a model write text for it, then verify the text matches. The label is never the model's opinion, so it's correct by construction.
- **Constrained decoding**: the model's output is restricted to tokens that keep it valid JSON of a given schema (llama-server turns the schema into a grammar). It guarantees the *shape* of the output, not that its content is right.
  Pre-filled labels would pull gold labels toward the suggesting model's errors.
- **Regression test**: a test that checks something which used to work still
  works. Every human-confirmed resolver output becomes one (`label check`).
- **Hash-based split**: deciding dev vs test from a hash of each example's id.
  Unlike a random shuffle, adding new data never moves old examples between splits.

- **Precision vs recall**: of the things a filter or matcher accepts, *precision*
  is the share that are right; *recall* is the share of all right things it
  accepts. Loosening a rule usually raises recall and lowers precision.
- **Noisy channel model**: imagine text was typed correctly and then passed
  through a "channel" that adds mistakes. Estimating how often each kind of
  mistake happens (deletion, insertion, swap, wrong key) lets us add realistic
  noise to synthetic data.
- **LLM-assisted filtering**: using a language model as a classifier to pick
  useful examples out of a large raw corpus.
- **Selection bias**: if a filter decides what enters a dataset, the dataset
  inherits the filter's blind spots. Checking a sample of rejected items
  estimates how much is missed.
- **Found data**: text that already exists (tweets, chats) rather than text
  written for the project; it is free of our prompting but may differ from
  the target use (messages to an expense bot).

### Models
- **LLM (large language model)**: a neural network trained to predict the
  next token of text. "Small" here means about 0.5–2B (billion) parameters.
- **Token**: the unit a model reads and writes, roughly a word piece.
  "petrol" might be 1 token; "dedh" might be 2.
- **Parameters / weights**: the numbers inside the model that training adjusts.
- **Instruct model**: a base model further trained to follow instructions. We start from one.
- **Prompting, zero-shot and few-shot**: using a model without training it.
  *Zero-shot* = instructions only. *Few-shot* = instructions plus a few worked
  examples in the prompt.
- **Fine-tuning**: continuing to train a pre-trained model on our own
  examples, so the behaviour is learned into the weights instead of explained
  in the prompt each time.
- **SFT (supervised fine-tuning)**: fine-tuning on (input, correct output) pairs.
- **LoRA (Low-Rank Adaptation)**: instead of updating all of the model's
  billions of weights, freeze them and train small extra matrices (an "adapter",
  often <1% of the size). Far less memory, and the result is a small file.
- **Quantisation**: storing weights with fewer bits (e.g. 4-bit instead of
  16-bit). The model becomes about 4× smaller and faster, with a small accuracy cost.
- **QLoRA**: LoRA trained on top of a 4-bit quantised base model. This is what
  makes fine-tuning fit on a free 16 GB T4 GPU.
- **Hyperparameters**: training settings we choose (learning rate, epochs, LoRA rank…).
- **Epoch**: one full pass over the training data.
- **Loss**: a number for how wrong the model's predictions are on the training answers (lower is better). Training is the automatic process of lowering it.
- **Gradient / backpropagation**: for every trainable weight, the direction and size of change that would lower the loss, computed automatically by calculus. The **optimizer** (AdamW here) applies those changes in small steps.
- **Learning rate (and warmup, cosine schedule)**: how big each weight change is. It ramps up from zero over the first ~3% of steps (warmup), then smoothly decays to zero (cosine).
- **Batch / gradient accumulation**: the number of examples averaged per weight update. Accumulation adds up gradients from several small batches before one update, so 4 × 4 behaves like 16 while using less memory.
- **Prompt masking (answer-only loss)**: the loss counts only the answer tokens, not the prompt, so the model learns to produce answers rather than to repeat questions.
- **Adapter**: the small set of LoRA weights produced by training (~35 MB); base model + adapter = fine-tuned model. **Fusing/merging** adds the adapter into the base weights to make one standalone model file.
- **Train/serve skew**: any difference between how inputs look in training and in use (e.g. a different prompt layout). It silently costs accuracy, so we check that both render the exact same prompt.
- **Paired comparison (paired bootstrap)**: when two models are scored on the same messages, compare them message by message and resample the *difference*. Most messages are easy for both, so the difference is much less noisy than either score; overlapping confidence intervals do not mean "no difference", and a paired CI that excludes 0 does mean one.
- **Saturation**: when a test set is so easy for a model that scores are near 100% and stop telling models apart. Our synthetic sets saturated after fine-tuning (0.998), so only the real set guides decisions.
- **Generalisation gap**: the difference between the score on data like the training data (synthetic 0.998) and on real data (0.74). Closing it is the main job of better training data.
- **Overfitting**: memorising training data instead of learning the pattern. It applies to hand-written rules too: rules fixed on seed 2's failures score 0.978 there but 0.943 on unseen seed 1.
  It shows up as training loss going down while dev accuracy stalls or drops.
- **Inference**: running a trained model to get outputs.
- **Decoding / constrained decoding**: decoding = how the model picks each next
  token. *Constrained* decoding only allows tokens that keep the output valid
  under a grammar (e.g. our JSON schema), so the JSON is always valid.
- **Hallucination**: the model outputs something not supported by the input
  (e.g. an amount that was never mentioned). Our spans make this detectable.
- **GGUF / llama.cpp**: llama.cpp is a fast C++ program for running LLMs on CPUs
  (and Apple chips); GGUF is its model file format.

### Evaluation
- **Baseline**: a simple reference system. A new method is only interesting if it beats the baselines.
  - *Floor*: the simplest thing that works (our rule-based extractor).
  - *Ceiling*: the strongest thing available (a big LLM).
- **Exact match**: the whole output for a message is right. Strict but easy to understand.
- **Precision / recall / F1**: for the records we predicted, *precision* = the
  fraction that are correct; *recall* = the fraction of true records we found;
  *F1* = their harmonic mean (high only if both are high).
- **Record matching**: a message can contain several expenses, so before scoring
  we pair each predicted record with the gold record it corresponds to.
- **Confidence interval (CI)** and **bootstrap**: with only 200 test messages,
  a score of 70% could plausibly be 64–76%. *Bootstrapping* estimates this
  range by re-scoring many random resamples of the test set. If two models'
  intervals overlap heavily, the difference may be noise.
- **Ablation**: removing or changing one thing (e.g. half the training data)
  to measure how much it contributes.
- **Error analysis**: reading the failures and grouping them into categories
  ("misses number words", "wrong date scope"). This tells us what to fix next.
- **Latency p50 / p95**: the time per request that 50% / 95% of requests stay under.
- **Confound**: two things changed at once, so you can't tell which one caused the result. Our
  v1 model was trained on Colab and v2 with MLX, so "v2 vs v1" mixed *data* with *training tool*.
- **Replication / replica run**: re-running one setting with only one thing changed to remove a
  confound. We retrained v1 with MLX: it scored 0.75 vs Colab's 0.74, so the tool doesn't matter
  and any v1 → v2 difference is about the data.
- **Probe (challenge) set**: a small set of hand-written tricky examples aimed at suspected weak
  spots. Good for *finding* problems; bad for *proving* a fix, because data built to fix the probes
  improves the probes by construction.
- **Goodhart's law**: "when a measure becomes a target, it stops being a good measure." Data v3
  raised the probe score 0.71 → 0.91 while real accuracy fell 0.82 → 0.75.
- **Clean benchmark**: timing models one at a time with nothing else using the GPU, after a few
  warm-up calls. Timings taken while other jobs run are not comparable.

---

## 3. How the code is organised

```
src/hinglish_expense/
├── schema.py        ← data shapes: Extraction (model output), Expense (final record)
├── grounding.py     ← "is every span really in the message?" check
├── resolve/
│   ├── text.py      ← spelling normalisation shared by all parsers
│   ├── numbers.py   ← "dedh sau", "2.5k", "teen sau pachaas" → Decimal
│   ├── dates.py     ← "kal", "parso", "pichle somvar", "5 tareekh" → date
│   ├── split.py     ← (amount, "4 log") → my share
│   └── __init__.py  ← resolve(extraction, ref_date) → list[Expense]
├── pipeline.py      ← Extractor interface + process(text, ref_date, extractor)
├── collect.py       ← test-set collection: make sheets, ingest replies, stats
├── whatsapp.py      ← private chat mining: import (filter + pseudonymise), report
├── datamine/        ← public data: variants.py (Dakshina), corpus.py (stage 1),
│                      llm_filter.py (stage 2), noise.py (noise model)
├── datagen/         ← synthetic data: lexicon.py, generate.py
├── label.py         ← interactive labelling, dev/test split, label consistency check
├── baselines/       ← rules.py (regex + lexicons), llm.py (prompted / fine-tuned via llama-server), oracle/nothing
├── eval/            ← matching, metrics, run, leaderboard, compare (paired bootstrap), review pages
├── datagen/llm_write.py ← label-first LLM-written training messages
└── train/prepare.py ← SFT files + leakage check
tests/               ← pytest unit tests for everything deterministic
```

### Key libraries
- **Pydantic**: we declare the schema as Python classes. It validates JSON
  against the schema (rejecting malformed model output) and can export a JSON
  Schema, which we'll reuse for prompts and constrained decoding.
- **pytest**: unit tests. The resolver must be very reliable, because any bug in
  it caps every model's score.

### Why `Decimal`?
Floats are binary approximations (`0.1 + 0.2 = 0.30000000000000004`). Money
must be exact, so amounts use Python's `Decimal`.

### How the number parser works (`resolve/numbers.py`)
1. **Normalise spelling.** Romanised Hindi has no standard spelling ("hazaar",
   "hazar", "hajar"). One normalisation function is applied to *both* the
   lexicon keys and the input, so the variants meet in the middle.
2. **Tokenise**: split "2.5k" into `2.5` and `k`, and drop "rs", "₹", "/-".
3. **Accumulate**, the way a human reads Indian numbers:
   - plain numbers (`teen`=3, `pachaas`=50, `250`) add to the current group;
   - `sau` (100) multiplies the current group;
   - `hazaar` (1,000), `lakh` (100,000), `crore` (10⁷) close the group and add
     it to the total;
   - fractional words: `dedh` = 1.5, `dhai` = 2.5, and modifiers that change
     the next number: `sawa` (+¼), `saadhe` (+½), `paune` (−¼).
     So "saadhe teen sau" = (3 + ½) × 100 = 350.
4. Anything unrecognised raises an error. The resolver turns it into a flag
   instead of guessing.

### How the date resolver works (`resolve/dates.py`)
Every message has a reference date (when it was sent). The resolver tries
patterns in order: no date → the reference date; `aaj`/`kal`/`parso` → 0/1/2
days back; "N din/hafte/mahine pehle" → N days/weeks/months back; weekday
names → the most recent such day; "5 tareekh" / "5th" / "5/12" → that day in
the most recent month where it isn't in the future. If nothing matches → the
reference date plus a `date_unresolved` flag.
