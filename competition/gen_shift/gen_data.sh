#!/usr/bin/env bash
# Addendum 3: generate every item set once, on one machine, with the run_pilot.sh seeds and sizes.
set -euo pipefail
cd "$(dirname "$0")"
for g in A B C H; do
  uv run python validate.py --gen generators/$g.py --name $g --n 750 --seed 999 --out data/$g/eval
done
for g in A B C; do for s in 0 1 2; do
  uv run python validate.py --gen generators/$g.py --name $g --n 3000 --seed $((1000 + s)) --out data/$g/train_s$s
done; done
