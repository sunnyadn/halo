#!/bin/bash
# Retrain the step-by-step adapter B_s1 (sunnyadn/qwen3-4b-tz-genshift-worked-B_s1) from a clean checkout, inside the
# Halo 1.3.0 image, from the repo root:
#   bash competition/gen_shift/train_worked.sh
# Downloads the step-by-step SFT file from the public dataset (checked against the sha256 we trained on), then runs Halo
# SFT with seed 1. About 10 minutes of training on one H100. train.sh retrains the direct-answer C_s1.
# The SFT file is downloaded rather than rebuilt because the worked solutions depend on the tz database: it was built
# with tzdata 2026.6 (IANA 2026f), which the Halo image does not pin. To rebuild it offline:
#   uv run --python 3.12 --with tzdata==2026.6 python competition/gen_shift/build_sft_worked.py --skill tz_worked \
#     --train <dataset>/B/train_s1/items.jsonl --eval-sets competition/gen_shift/data/{A,B,C,H}/eval/items.jsonl \
#     --n-train 2000 --out B_s1.jsonl
set -euo pipefail
cd "$(dirname "$0")/../.."                       # repository root
G=competition/gen_shift
DATASET=${GENSHIFT_DATASET:-sunnyadn/tz-meeting-genshift}
W=$G/work; mkdir -p "$W/data"
[ -f "$W/data/sft_worked/B_s1.jsonl" ] || hf download "$DATASET" --repo-type dataset --local-dir "$W/data" --include "sft_worked/B_s1.jsonl"
echo "f05c758ab8656c54846c9b6528a1c101f30d7322109692fc4090e9fc22830f4d  $W/data/sft_worked/B_s1.jsonl" | sha256sum -c -
mkdir -p "$W/sft_worked" && cp "$W/data/sft_worked/B_s1.jsonl" "$W/sft_worked/B_s1.jsonl"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py $G/halo_configs/qwen3_4b_tz_worked_lora_B_s1.yaml --seed=1 --data_seed=1 --report_to=none
