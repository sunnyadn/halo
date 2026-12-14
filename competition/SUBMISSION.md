# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: nebius, modal
- Team lead: @sunnyadn
- Branch of the public fork that holds the final code: ft-genshift
- [Post on X](https://x.com/SunnyYang1999/status/2132358684315619346)

## What changed and why

Four models each wrote, from one spec, a program that generates questions and checked answers for one task:
scheduling a meeting across time zones. We LoRA-tuned Qwen3-4B-Instruct-2507 in Halo on items from one generator at a
time and tested on all four generators, one of which (H) was never used for training. On average, gains measured on the training
generator's own items overstate the gains on other generators' items. In the comparison fixed before training (plain
accuracy, 500 items per set), the own-generator gain exceeds the mean gain on the other two training generators by 9.9
points for direct-answer students and 28.3 points for step-by-step students. Standardizing to the held-out
generator's item mix, chosen after seeing results, gives 6.1 and 30.0 (13.2 against H for step-by-step). The own test
set ranks the direct-answer students C first and H ranks C last. These are mean ranks on all items. In the separate
standardized analysis, no pair met the criterion for a stable reversal (0 of 6). The submitted adapter is the direct-answer LoRA trained on
generator C with seed 1. Code, data generators and analysis are in `competition/gen_shift/`.

## Result

The base model answered **261 of 1,986** items correctly. The submitted adapter answered **535**.
After evaluation we removed 14 matches with training inputs. We ignored only participant names and kept the participant order.
The raw result on all 2,000 items was 273 to 549. All three decoding seeds gave identical replies for each model.

| Set | Scored | Base | Adapter | All | Base | Adapter |
|---|---:|---:|---:|---:|---:|---:|
| A | 500 | 5 | 49 | 500 | 5 | 49 |
| B | 500 | 2 | 70 | 500 | 2 | 70 |
| C | 486 | 246 | 371 | 500 | 258 | 385 |
| H | 500 | 8 | 45 | 500 | 8 | 45 |

The net gain was 274 items, including 238 with no solution. We retrained C_s1 on [Modal](gen_shift/modal_runs/direct.md) because ARC was offline.
[Nebius Token Factory](gen_shift/generators/raw/nebius_call.py) supplied the models that wrote generators C and H.
We used one H100, bf16, batch 128, greedy decoding, up to 1,024 new tokens and decoding seeds 0, 1 and 2.

## How to reproduce

```bash
bash competition/gen_shift/train.sh
```

Run the following evaluation in the Halo 1.3.0 image.
`bash competition/gen_shift/eval.sh --adapter sunnyadn/qwen3-4b-tz-genshift-C_s1 --seed 0 --out ft.json`, with
`--adapter none` for the base model. Run `python competition/gen_shift/paired_score.py` to check both scores from saved replies.
For generator gaps and rank checks run
`python competition/gen_shift/reanalysis/replay.py` (CPU, NumPy).

## What it builds on

Qwen/Qwen3-4B-Instruct-2507 (base model). We adapted Halo 1.3.0’s `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` for the scheduling data.

## Limits

One task, one 4B student, three training generators and one held-out generator. The standardized view was chosen after
seeing results. Most of the gain comes from answering “no slot” more often. On A, B and H the adapter gave that answer on 150 of 196 unsolvable items (76.5%) and on 985 of 1,304 solvable items (75.5%). The base model gave it on 123 of those 1,304 solvable items. With the original weights, tool use
regressed slightly on BFCL parallel (-3.0), parallel-multiple (-4.5) and irrelevance (-2.1 points); IFEval and BFCL
simple and multiple combined, live_simple and live_multiple did not drop, MMLU went from 76.8 to 76.7 and GSM8K dropped 1 to 2 points.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sunnyadn, 2026-12-13
