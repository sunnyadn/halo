#!/bin/bash
# Rebuild the full result table of the write-up from released artifacts, on one GPU, from the repo root or anywhere:
#   bash competition/gen_shift/reproduce_table.sh
# Without GENSHIFT_ADAPTERS set it only runs reanalysis/replay.py (CPU, NumPy). With it, the steps are: fetch the 9 pilot adapters (A/B/C x training seeds 0, 1, 2); score the base model and
# each adapter with eval.sh on the 500-item eval sets of A, B, C and the held-out H; then
#   - matrix.py: the 3x3 transfer table, the pre-registered G with its seed SE, the verdict;
#   - reanalysis/stratified.py: the item-type-standardized G (Addendum 5 Part 1; strata n_offsets {2, 3+} x
#     date_cross, weights = H's item mix, from the frozen, outcome-blind reanalysis/features.json).
# The submitted adapter alone is scored with eval.sh (see submission.yaml); this script is for the full study.
# Greedy decoding in bf16: another GPU type or batch size can flip a few near-tie items per 500 (README).
set -euo pipefail
cd "$(dirname "$0")"
# The 9 original adapters are not published (the cluster holding them could not be reached at submission time).
# Without them, recompute the tables from the saved per-item scores instead. To rerun every model, point
# GENSHIFT_ADAPTERS at an HF repo or local directory with subfolders A_s0 ... C_s2.
if [ -z "${GENSHIFT_ADAPTERS:-}" ]; then
  echo "GENSHIFT_ADAPTERS not set: recomputing generator gaps and rank checks from saved scores (reanalysis/replay.py)"
  exec python reanalysis/replay.py
fi
ADAPTERS=$GENSHIFT_ADAPTERS
W=work/repro; mkdir -p "$W/results"
if [ -d "$ADAPTERS" ]; then ln -sfn "$(cd "$ADAPTERS" && pwd)" "$W/adapters"; else hf download "$ADAPTERS" --local-dir "$W/adapters"; fi
[ -f "$W/results/base.json" ] || bash eval.sh --adapter none --name base --out "$W/results/base.json"
for g in A B C; do for s in 0 1 2; do
  r=${g}_s${s}
  [ -f "$W/results/$r.json" ] || bash eval.sh --adapter "$W/adapters/$r" --name "$r" --train-gen "$g" --train-seed "$s" \
    --out "$W/results/$r.json"
done; done
python matrix.py --results "$W/results" --train-gens A B C --heldout H --out "$W/matrix.json" | tee "$W/matrix.txt"
python reanalysis/stratified.py "$W/results" "$W/standardized" | tee "$W/standardized.txt"
