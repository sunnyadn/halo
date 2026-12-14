#!/bin/bash
# One-command eval (run inside the Halo training image): bash eval.sh --adapter <dir|hf-repo|none> --seed 0 --out results.json
set -euo pipefail
cd "$(dirname "$0")"
exec python eval_hf.py "$@"
