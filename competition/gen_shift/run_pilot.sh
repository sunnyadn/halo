#!/usr/bin/env bash
# Pilot runbook (skill 1). Stages: data (CPU) | sft (GPU, Halo) | serve (GPU, vLLM) | gate | eval | matrix (CPU).
# Order and the go/no-go gate are in halo_sft.md. `data` and `matrix` are exercised by tests/test_runbook.py on CPU;
# sft/serve/gate/eval have not been run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"

SKILL=${SKILL:-tz}
W=${WORK:-$HERE}                         # holds generators/, data/, checkpoints/, results/
TRAIN_GENS=(${TRAIN_GENS:-A B C})        # $W/generators/<name>.py, written from spec_tz.md by different families
HELDOUT=${HELDOUT:-H}                    # never trained on; scored only (plan.md addendum)
SEEDS=(${SEEDS:-0 1 2})                  # seed s = generate() seed 1000+s for the data AND the SFT seed
EVAL_SEED=${EVAL_SEED:-999}
N_EVAL=${N_EVAL:-500}
N_TRAIN=${N_TRAIN:-2000}
OVERGEN_PCT=${OVERGEN_PCT:-150}          # generate 1.5x: up to a third of items may be rejected
HALO_REPO=${HALO_REPO:-$HOME/halo}       # git clone -b competition https://github.com/whitecircle/halo
HALO_IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.32.0}
BASE_MODEL=Qwen/Qwen3-4B-Instruct-2507
PY=(python3)

scratch() {  # large volume for HF cache and tmp, resolved as Halo's CLAUDE.md does; override with D=...
  if [ -z "${D:-}" ]; then
    D=$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' | sort -rn | head -1 | awk '{print $2}') || true
  fi
  [ -n "${D:-}" ] || { echo "no large scratch volume found; set D=/path/with/50GB+ free" >&2; exit 1; }
  mkdir -p "$D/hf" "$D/tmp"
}

eval_items() { for g in "${TRAIN_GENS[@]}" "$HELDOUT"; do echo "$g=$W/data/$g/eval/items.jsonl"; done; }

stage_data() {
  :  # uses the current Python environment
  if [ ! -f "$W/generators/MANIFEST.json" ]; then
    "${PY[@]}" manifest.py --train $(for g in "${TRAIN_GENS[@]}"; do echo "$g=$W/generators/$g.py"; done) \
      --heldout "$HELDOUT=$W/generators/$HELDOUT.py" --out "$W/generators/MANIFEST.json"
  fi
  for g in "${TRAIN_GENS[@]}" "$HELDOUT"; do
    # Addendum 3: items are generated once (gen_data.sh) and shipped; regenerate only if missing
    [ -f "$W/data/$g/eval/report.json" ] || "${PY[@]}" validate.py --skill "$SKILL" --gen "$W/generators/$g.py" --name "$g" \
      --n $((N_EVAL * OVERGEN_PCT / 100)) --seed "$EVAL_SEED" --out "$W/data/$g/eval"
  done
  local sets=()
  for g in "${TRAIN_GENS[@]}" "$HELDOUT"; do sets+=("$W/data/$g/eval/items.jsonl"); done
  for g in "${TRAIN_GENS[@]}"; do
    for s in "${SEEDS[@]}"; do
      [ -f "$W/data/$g/train_s$s/report.json" ] || "${PY[@]}" validate.py --skill "$SKILL" --gen "$W/generators/$g.py" --name "$g" \
        --n $((N_TRAIN * OVERGEN_PCT / 100)) --seed $((1000 + s)) --out "$W/data/$g/train_s$s"
      "${PY[@]}" build_sft.py --skill "$SKILL" --train "$W/data/$g/train_s$s/items.jsonl" \
        --eval-sets "${sets[@]}" --n-train "$N_TRAIN" --out "$W/data/sft/${g}_s$s.jsonl"
    done
  done
}

stage_sft() {
  scratch
  mkdir -p "$W/checkpoints" "$W/logs" "$W/halo_configs"
  docker pull "$HALO_IMAGE"
  local cmds="" todo=()
  for g in "${TRAIN_GENS[@]}"; do
    for s in "${SEEDS[@]}"; do
      run="${g}_s$s"
      [ -e "$W/checkpoints/$run/final" ] && continue  # done earlier (e.g. by the gate run)
      todo+=("$run")
      sed "s/__RUN__/$run/g" halo_configs/qwen3_4b_tz_lora.yaml > "$W/halo_configs/run_$run.yaml"
      cmds+="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py /work/halo_configs/run_$run.yaml --seed=$s --data_seed=$s > /work/logs/sft_$run.log 2>&1 && "
    done
  done
  if [ ${#todo[@]} -gt 0 ]; then
    # One container, runs in sequence: pays the image start once.
    docker run --rm --name gen-shift-sft --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
      --shm-size=64g -e HF_HOME="$D/hf" -e HF_DATASETS_CACHE="$D/hf/datasets" -e TMPDIR="$D/tmp" \
      -e HALO_DATA_ROOT="$D" -v "$HALO_REPO":/workspace -v "$W":/work -v "$D:$D" -w /workspace \
      "$HALO_IMAGE" bash -lc "${cmds} true"
  fi
  for run in "${todo[@]}"; do
    last=$(ls -d "$W/checkpoints/$run"/checkpoint-* | sort -V | tail -1)
    test -f "$last/adapter_config.json" || { echo "no adapter in $last" >&2; exit 1; }
    ln -sfn "$(basename "$last")" "$W/checkpoints/$run/final"
  done
}

stage_serve() {
  scratch
  local mods=()
  for g in "${TRAIN_GENS[@]}"; do for s in "${SEEDS[@]}"; do
    mods+=("${g}_s$s=/work/checkpoints/${g}_s$s/final"); done; done
  docker rm -f gen-shift-vllm >/dev/null 2>&1 || true
  docker run -d --name gen-shift-vllm --gpus all --ipc=host -p 8000:8000 -e HF_HOME="$D/hf" \
    -v "$D:$D" -v "$W":/work "$VLLM_IMAGE" \
    --model "$BASE_MODEL" --served-model-name base --enable-lora --max-lora-rank 32 --max-loras 2 \
    --max-cpu-loras 12 --lora-modules "${mods[@]}" --max-model-len 4096 --seed 0 --gpu-memory-utilization 0.90
  until curl -sf localhost:8000/v1/models >/dev/null; do
    docker inspect -f '{{.State.Running}}' gen-shift-vllm | grep -q true || { docker logs gen-shift-vllm | tail -50; exit 1; }
    sleep 5
  done
  curl -s localhost:8000/v1/models | python3 -c "import json,sys; print([m['id'] for m in json.load(sys.stdin)['data']])"
}

stage_gate() {  # after `TRAIN_GENS=A SEEDS=0` sft + serve: does SFT move accuracy at all?
  local g=${TRAIN_GENS[0]} s=${SEEDS[0]}
  "${PY[@]}" eval.py --skill "$SKILL" --model base --items "$g=$W/data/$g/eval/items.jsonl" --limit "$N_EVAL" \
    --out "$W/results/gate/base.json"
  "${PY[@]}" eval.py --skill "$SKILL" --model "${g}_s$s" --train-gen "$g" --seed "$s" \
    --items "$g=$W/data/$g/eval/items.jsonl" --limit "$N_EVAL" --out "$W/results/gate/${g}_s$s.json"
  python3 - "$W/results/gate/base.json" "$W/results/gate/${g}_s$s.json" "$g" <<'EOF'
import json, sys
b, t, g = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
gain = t["scores"][g]["acc"] - b["scores"][g]["acc"]
print(f"gate: base {b['scores'][g]['acc']:.3f} -> trained {t['scores'][g]['acc']:.3f}, gain(i,i) = {gain:+.3f}")
print("GO" if gain >= 0.05 else "STOP: gain(i,i) < 0.05; report to the owner before spending on the other 8 runs")
EOF
}

stage_eval() {
  local items=($(eval_items))
  "${PY[@]}" eval.py --skill "$SKILL" --model base --items "${items[@]}" --limit "$N_EVAL" --out "$W/results/base.json"
  for g in "${TRAIN_GENS[@]}"; do for s in "${SEEDS[@]}"; do
    "${PY[@]}" eval.py --skill "$SKILL" --model "${g}_s$s" --train-gen "$g" --seed "$s" --items "${items[@]}" \
      --limit "$N_EVAL" --out "$W/results/${g}_s$s.json"
  done; done
}

stage_matrix() {
  "${PY[@]}" matrix.py --results "$W/results" --train-gens "${TRAIN_GENS[@]}" --heldout "$HELDOUT" \
    --validate "$W"/data/*/*/report.json --manifest "$W/generators/MANIFEST.json" --out "$W/results/matrix.json"
}

"stage_$1"
