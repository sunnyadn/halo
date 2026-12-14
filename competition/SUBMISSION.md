# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: nebius
- Team lead: @sunnyadn
- Branch of the public fork that holds the final code: ft-genshift

## What changed and why

Four models each wrote, from one spec, a program that generates questions and checked answers for one task:
scheduling a meeting across time zones. We LoRA-tuned Qwen3-4B-Instruct-2507 in Halo on items from one generator at a
time and tested on all four generators, one of which (H) was never used for training. Gains measured on the training
generator's own items overstate the gains on other generators' items. In the comparison fixed before training (plain
accuracy, 500 items per set), the own-generator gain exceeds the mean gain on the other two training generators by 9.9
points for direct-answer students and 28.3 points for step-by-step students. Standardizing to the held-out
generator's item mix, chosen after seeing results, gives 6.1 and 30.0 (13.2 against H for step-by-step). The own test
set ranks the direct-answer students C first and H ranks C last. These are mean ranks on all items. In the separate
standardized analysis, no pair met the criterion for a stable reversal (0 of 6). The submitted adapter is the direct-answer LoRA trained on
generator C with seed 1. Code, data generators and analysis are in `competition/gen_shift/`.

## Result

Exact-match accuracy of Qwen/Qwen3-4B-Instruct-2507 on 2,000 items (500 from each of the four generators' eval
sets), base model 0.1365 (273 items) and with the adapter 0.2745 (549 items). Greedy decoding, max 1024 new tokens,
batch 128, bf16, one H100, Halo hopper-1.3.0 image, eval seeds 0, 1 and 2 (identical replies), training seed 1.
The adapter was retrained with `train.sh` because the cluster holding the original weights could not be reached at
submission time (original weights: 271 -> 550).

- set A: 0.010 -> 0.098
- set B: 0.004 -> 0.140
- set C (the adapter's own training generator): 0.516 -> 0.770
- set H (held-out generator, never trained on): 0.016 -> 0.090

Net gain 276 items, 238 of them no-solution items.

## How to reproduce

```bash
bash competition/gen_shift/train.sh
```

Retrains the adapter on one H100 in about 10 minutes (about 6 of them training). Scoring:
`bash competition/gen_shift/eval.sh --adapter sunnyadn/qwen3-4b-tz-genshift-C_s1 --seed 0 --out ft.json`, with
`--adapter none` for the base model (one GPU, about 5 minutes each). Generator gaps and rank checks from saved scores:
`python competition/gen_shift/reanalysis/replay.py` (CPU, NumPy).

## What it builds on

Qwen/Qwen3-4B-Instruct-2507 (base model). Nothing else reused.

## Limits

One task, one 4B student, three training generators and one held-out generator. The standardized view was chosen after
seeing results. C_s1 gains mostly by recognizing no-solution items. With the original weights, tool use
regressed slightly on BFCL parallel (-3.0), parallel-multiple (-4.5) and irrelevance (-2.1 points); IFEval and BFCL
simple and live did not drop, MMLU went from 76.8 to 76.7 and GSM8K dropped 1 to 2 points.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
