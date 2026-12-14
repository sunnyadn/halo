#!/bin/bash
# Retrain the direct-answer comparison adapter C_s1 from a clean checkout, inside the Halo 1.3.0 image, from the repo root:
#   bash competition/gen_shift/train.sh
# Downloads the public dataset, rebuilds the SFT file (its sha256 must match the one we trained on), then runs Halo SFT
# with seed 1. About 6 minutes of training on one H100.
set -euo pipefail
cd "$(dirname "$0")/../.."                       # repository root
G=competition/gen_shift
W=$(mktemp -d /tmp/halo-C-s1.XXXXXXXX)
echo "Training outputs: $W/checkpoints/C_s1"
mkdir -p "$W/sft"
sed "s|competition/gen_shift/work/|$W/|g" "$G/halo_configs/qwen3_4b_tz_lora_C_s1.yaml" > "$W/train.yaml"
python $G/inputs_hf.py
python $G/build_sft.py --skill tz --train "$G/data/C/train_s1/items.jsonl" \
  --eval-sets $G/data/A/eval/items.jsonl $G/data/B/eval/items.jsonl $G/data/C/eval/items.jsonl $G/data/H/eval/items.jsonl \
  --n-train 2000 --out "$W/sft/C_s1.jsonl"
echo "ff26b043e91585f03a0e5a90a7c4b3746b469adf6af938192c5b6c549d83dec9  $W/sft/C_s1.jsonl" | sha256sum -c -
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "$W/train.yaml" --seed=1 --data_seed=1 --report_to=none
