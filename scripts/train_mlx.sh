#!/usr/bin/env bash
# Local LoRA fine-tuning on Apple Silicon with MLX, then export to GGUF for llama-server.
#
#   scripts/train_mlx.sh <name> <hf_model_dir> <data_dir> <quant>
#   scripts/train_mlx.sh qwen3-1.7b-v2 ~/fieldmind-build/hf/s226/Qwen3-1.7B data/train/mlx_v2 Q8_0
#
# Same recipe as notebooks/finetune_lora.ipynb (rank 16, alpha 32, all linear layers, 2 epochs,
# lr 2e-4 cosine, effective batch 16, prompt masked). The quantisation matches the baseline GGUF
# of the same model, so fine-tuned vs not-fine-tuned differ only in training.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; BASE=$2; DATA=$3; QUANT=$4
OUT=models/$NAME
LLAMA_CPP=${LLAMA_CPP:-$HOME/fieldmind-build/llama.cpp}
mkdir -p "$OUT"
STEPS=$(grep -oE 'arguments: \[[^,]+, *[0-9]+' "$DATA/lora.yaml" | grep -oE '[0-9]+$')
WARM=$(grep -oE 'warmup: *[0-9]+' "$DATA/lora.yaml" | grep -oE '[0-9]+$')
BATCH=${BATCH:-4}                       # per mini-batch; 4 fits next to other GPU users on 24 GB
ACCUM=$((16 / BATCH))                   # effective batch 16, as in the notebook
# mlx-lm counts --iters in MINI-batches and updates weights every ACCUM of them, while the LR
# schedule counts weight updates: so iters = updates x ACCUM.
ITERS=$(((STEPS + WARM) * ACCUM))

echo "== train $NAME: $((STEPS + WARM)) weight updates = $ITERS mini-batches of $BATCH"
uv run --no-project --with mlx-lm python -m mlx_lm lora --model "$BASE" --train --data "$DATA" -c "$DATA/lora.yaml" \
  --fine-tune-type lora --num-layers -1 --batch-size $BATCH --grad-accumulation-steps $ACCUM --iters "$ITERS" \
  --learning-rate 2e-4 --optimizer adamw --mask-prompt --max-seq-length 512 --grad-checkpoint \
  --steps-per-report 100 --steps-per-eval 800 --val-batches 25 --save-every 2000 --seed 13 \
  --adapter-path "$OUT/adapter" 2>&1 | tee "$OUT/train.log"

echo "== fuse adapter into the base weights"
uv run --no-project --with mlx-lm python -m mlx_lm fuse --model "$BASE" --adapter-path "$OUT/adapter" \
  --save-path "$OUT/fused" 2>&1 | tail -2

echo "== convert to GGUF (f16) and quantise to $QUANT"
uv run --no-project --with numpy --with torch --with safetensors --with sentencepiece --with transformers \
  --with protobuf --with pyyaml python "$LLAMA_CPP/convert_hf_to_gguf.py" "$OUT/fused" --outtype f16 \
  --outfile "$OUT/model-f16.gguf" 2>&1 | tail -2
if [ "$QUANT" = Q4_0 ]; then
  llama-quantize --pure --token-embedding-type q8_0 "$OUT/model-f16.gguf" "$OUT/model-$QUANT.gguf" "$QUANT" 2>&1 | tail -1
else
  llama-quantize --pure "$OUT/model-f16.gguf" "$OUT/model-$QUANT.gguf" "$QUANT" 2>&1 | tail -1
fi
rm -rf "$OUT/fused" "$OUT/model-f16.gguf"       # large intermediates; the adapter + quantised GGUF stay
ls -la "$OUT"
