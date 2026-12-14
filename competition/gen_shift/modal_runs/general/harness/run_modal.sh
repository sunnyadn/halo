#!/bin/bash
# Modal port of arc/run_inner2.sh (same vLLM flags, same lm_eval / bfcl_gen command lines).
# Differences: paths (G/SNAP/adapters), no venv activation (lm-eval installed into the image python),
# "check" task dropped, and PAR=1 runs each model's tasks concurrently instead of sequentially (scheduling only).
# Usage: run_modal.sh <models comma> <limit: 0=full> <outroot> <adapters name=path comma> [tasks] [PAR 0/1]
set -u
MODELS=$1; LIMIT=$2; OUT=$3; ADAPTERS=$4; TASKS=${5:-ifeval,gsm8k,bfcl,mmlu,gsm8kboxed}; PAR=${6:-1}
has() { [[ ",$TASKS," == *",$1,"* ]]; }
NLORA=$(echo ${ADAPTERS//,/ } | wc -w); [ $NLORA -lt 1 ] && NLORA=1
G=/opt/genability            # scripts + tasks (baked into image)
GV=/mnt/v/genability         # bfcl_prompts.jsonl (built by prep on CPU)
SNAP=/mnt/v/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554
PORT=$((20000 + RANDOM % 20000))
mkdir -p $OUT
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 NLTK_DATA=/opt/nltk_data TOKENIZERS_PARALLELISM=false
nvidia-smi -L; date -u
LORA_ARGS=()
for a in ${ADAPTERS//,/ }; do LORA_ARGS+=("$a"); done
LM=(); [ ${#LORA_ARGS[@]} -gt 0 ] && LM=(--lora-modules "${LORA_ARGS[@]}")
echo "loras: ${LORA_ARGS[*]}"
vllm serve $SNAP --served-model-name base --host 127.0.0.1 --port $PORT \
  --enable-lora --max-lora-rank 32 --max-loras $NLORA --max-cpu-loras 8 "${LM[@]}" \
  --max-model-len 16384 --generation-config vllm --seed 0 --gpu-memory-utilization 0.90 --max-num-seqs 256 \
  > $OUT/vllm_server.log 2>&1 &
VPID=$!
for i in $(seq 1 180); do
  curl -sf http://127.0.0.1:$PORT/v1/models > $OUT/served_models.json 2>/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vllm died"; tail -50 $OUT/vllm_server.log; exit 1; }
  sleep 5
done
cat $OUT/served_models.json | python -c "import json,sys; print('served:', [m['id'] for m in json.load(sys.stdin)['data']])"
date -u

LIMARG=(); [ "$LIMIT" != "0" ] && LIMARG=(--limit $LIMIT)
MA="base_url=http://127.0.0.1:$PORT/v1/chat/completions,num_concurrent=64,max_retries=5,timeout=7200,tokenized_requests=False,tokenizer_backend=None"

t_ifeval() { lm_eval run --model local-chat-completions --model_args "model=$M,$MA" --apply_chat_template \
     --tasks ifeval --output_path $O/lmeval --log_samples --seed 1234 "${LIMARG[@]}" > $O/ifeval.log 2>&1
  echo "$M ifeval done rc=$? $(( $(date +%s)-t0 ))s"; }
t_gsm8k() { lm_eval run --model local-chat-completions --model_args "model=$M,$MA" --apply_chat_template --fewshot_as_multiturn \
     --tasks gsm8k_cot_llama --num_fewshot 8 --gen_kwargs max_gen_toks=2048 --output_path $O/lmeval --log_samples --seed 1234 "${LIMARG[@]}" > $O/gsm8k.log 2>&1
  echo "$M gsm8k done rc=$? $(( $(date +%s)-t0 ))s"; }
t_bfcl() { local BL=(); [ "$LIMIT" != "0" ] && BL=(--limit $LIMIT)
  python $G/bfcl_gen.py --prompts $GV/bfcl_prompts.jsonl --model $M --out $O/bfcl_result --base-url http://127.0.0.1:$PORT/v1 \
     --max-tokens 4096 --concurrency 64 "${BL[@]}" > $O/bfcl_gen.log 2>&1
  echo "$M bfcl done rc=$? $(( $(date +%s)-t0 ))s"; }
t_mmlu() { lm_eval run --model local-chat-completions --model_args "model=$M,$MA" --apply_chat_template --include_path $G/tasks \
     --tasks mmlu_cot_simpleevals --output_path $O/lmeval --log_samples --seed 1234 "${LIMARG[@]}" > $O/mmlu.log 2>&1
  echo "$M mmlu done rc=$? $(( $(date +%s)-t0 ))s"; }
t_gsm8kboxed() { lm_eval run --model local-chat-completions --model_args "model=$M,$MA" --apply_chat_template --include_path $G/tasks \
     --tasks gsm8k_boxed_zeroshot --output_path $O/lmeval --log_samples --seed 1234 "${LIMARG[@]}" > $O/gsm8kboxed.log 2>&1
  echo "$M gsm8kboxed done rc=$? $(( $(date +%s)-t0 ))s"; }

run_model() {
  local M=$1 O=$OUT/$1; mkdir -p $O
  local t0=$(date +%s)
  # mmlu first: it is the longest task
  for T in mmlu ifeval gsm8k bfcl gsm8kboxed; do
    has $T || continue
    if [ "$PAR" = "1" ]; then t_$T & else t_$T; fi
  done
  wait
}
for M in ${MODELS//,/ }; do run_model $M & done
wait $(jobs -p | grep -v "^$VPID$")
date -u
kill $VPID; sleep 5
echo ALL_DONE
