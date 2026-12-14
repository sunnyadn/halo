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
W=$(mktemp -d /tmp/halo-B-s1.XXXXXXXX)
echo "Training outputs: $W/checkpoints_worked/B_s1"
sed "s|competition/gen_shift/work/|$W/|g" "$G/halo_configs/qwen3_4b_tz_worked_lora_B_s1.yaml" > "$W/train.yaml"
hf download "$DATASET" sft_worked/B_s1.jsonl --repo-type dataset --revision 7f3eb5d7ee568490e573171facf4fc7e6ad67b3a --local-dir "$W"
echo "f05c758ab8656c54846c9b6528a1c101f30d7322109692fc4090e9fc22830f4d  $W/sft_worked/B_s1.jsonl" | sha256sum -c -
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py "$W/train.yaml" --seed=1 --data_seed=1 --report_to=none
