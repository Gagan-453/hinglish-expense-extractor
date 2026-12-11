"""Write notebooks/finetune_lora.ipynb (kept as code so the notebook is reviewable in diffs).

    uv run python scripts/make_notebook.py
"""

import json
from pathlib import Path

CELLS = [
("md", """# LoRA fine-tuning: Hinglish expense extractor

Runs on **free Colab (T4 GPU)**. Steps:
1. `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
2. When asked, upload **`data/train/sft_v1.jsonl`** from the project (synthetic data only, nothing private).
3. Wait ~30–45 min. At the end the browser downloads **`adapter.gguf`** (~35–70 MB).
4. Put it in the project's `models/` folder and tell Claude.

What happens: the base model's weights stay frozen; small LoRA matrices are trained on
(message → correct JSON) pairs; only the prompt part is excluded from the loss, so the model
learns to *produce the answer*, not to repeat the question."""),

("md", "## 1. Settings: pick the model here"),
("code", """MODEL = "Qwen/Qwen3-1.7B"                 # or "unsloth/Llama-3.2-3B-Instruct" (same weights as Meta's, no login)
EPOCHS = 2                                # passes over the training data
LR = 2e-4                                 # learning rate: how big each weight nudge is
LORA_R, LORA_ALPHA = 16, 32               # adapter size (rank) and its scaling
BATCH, GRAD_ACCUM = 8, 2                  # 8 examples per step, gradients summed over 2 steps -> effective 16
MAX_LEN = 512                             # tokens; our examples are ~120-250
SEED = 13"""),

("md", "## 2. Install libraries (Colab already has PyTorch)"),
("code", """!pip -q install -U "transformers>=4.51" "peft>=0.15" accelerate datasets
import torch; print(torch.__version__, torch.cuda.get_device_name(0))"""),

("md", "## 3. Upload the training file"),
("code", """import json, os
if not os.path.exists("sft_v1.jsonl"):
    from google.colab import files
    files.upload()                         # choose data/train/sft_v1.jsonl
rows = [json.loads(l) for l in open("sft_v1.jsonl")]
train_rows = [r for r in rows if r["split"] == "train"]
val_rows = [r for r in rows if r["split"] == "val"]
print(len(train_rows), "train /", len(val_rows), "val")
print(rows[0]["messages"][1]["content"], "->", rows[0]["messages"][2]["content"])"""),

("md", """## 4. Load the base model and attach LoRA
fp16 on the T4 (it has no fast bf16). PEFT keeps the small adapter weights in fp32 for stable training."""),
("code", """from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, device_map={"": 0})
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()"""),

("md", """## 5. Turn each example into tokens
The prompt is rendered with the model's own chat template, exactly as llama-server will render it
at evaluation (thinking switched off for Qwen3). Labels are `-100` (ignored) on the prompt, so the
loss only counts the answer tokens."""),
("code", """END = tok.eos_token                       # <|im_end|> for Qwen, <|eot_id|> for Llama
def render_prompt(msgs):
    return tok.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)

def encode(r):
    p = tok(render_prompt(r["messages"]), add_special_tokens=False)["input_ids"]
    a = tok(r["messages"][2]["content"] + END, add_special_tokens=False)["input_ids"]
    ids = (p + a)[:MAX_LEN]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": ([-100] * len(p) + a)[:MAX_LEN]}

from datasets import Dataset
train_ds = Dataset.from_list([encode(r) for r in train_rows])
val_ds = Dataset.from_list([encode(r) for r in val_rows])
lens = [len(x) for x in train_ds["input_ids"]]
print("tokens per example: max", max(lens), "mean", sum(lens) // len(lens))
print(render_prompt(train_rows[0]["messages"]) + train_rows[0]["messages"][2]["content"] + END)"""),

("md", """## 6. Train
Watch `loss` (training) and `eval_loss` (held-out synthetic): both should fall. If `eval_loss`
starts rising while `loss` keeps falling, the model is overfitting (memorising)."""),
("code", """import inspect, math
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
steps = math.ceil(len(train_ds) / (BATCH * GRAD_ACCUM)) * EPOCHS
wanted = dict(
    output_dir="out", num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.03 * steps)),
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACCUM,
    fp16=(dtype == torch.float16), bf16=(dtype == torch.bfloat16), logging_steps=20,
    eval_strategy="steps", eval_steps=100, save_strategy="no", report_to="none", seed=SEED,
    group_by_length=True, remove_unused_columns=False)
# transformers renames/removes arguments between versions: keep only the ones this version knows
ok = set(inspect.signature(TrainingArguments.__init__).parameters)
print("skipped (not in this version):", [k for k in wanted if k not in ok])
args = TrainingArguments(**{k: v for k, v in wanted.items() if k in ok})
print("total steps:", steps, "warmup:", args.warmup_steps)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
trainer.train()"""),

("md", "## 7. Quick check on held-out synthetic examples (the real score is computed later on the laptop)"),
("code", """model.eval()
ok = 0
for r in val_rows[:60]:
    enc = tok(render_prompt(r["messages"]), return_tensors="pt", add_special_tokens=False).to(0)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=False)
    pred = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    gold = r["messages"][2]["content"]
    try:
        ok += json.loads(pred) == json.loads(gold)
    except json.JSONDecodeError:
        pass
print(f"exact JSON match on 60 val examples: {ok}/60")
print(r["messages"][1]["content"], "\\n->", pred)"""),

("md", """## 8. Save the adapter and convert it for llama.cpp
`convert_lora_to_gguf.py` turns the PEFT adapter into a GGUF LoRA file that llama-server loads on top
of the base model already on the laptop (`--lora adapter.gguf`)."""),
("code", """model.save_pretrained("adapter")
tok.save_pretrained("adapter")
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
!pip -q install sentencepiece protobuf
!python llama.cpp/convert_lora_to_gguf.py adapter --base-model-id {MODEL} --outtype f16 --outfile adapter.gguf
!ls -la adapter.gguf"""),

("code", """import shutil
from google.colab import files
shutil.make_archive("adapter_peft", "zip", "adapter")   # backup: the raw PEFT adapter
files.download("adapter.gguf")
files.download("adapter_peft.zip")"""),
]


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "cells": [cell(k, s) for k, s in CELLS]}
out = Path(__file__).resolve().parents[1] / "notebooks" / "finetune_lora.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", out)
