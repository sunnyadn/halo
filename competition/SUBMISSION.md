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

We fine-tuned Qwen3-4B with Halo to find the earliest meeting time that works for everyone across time zones.
We trained on questions from generator B with step-by-step solutions from our solver. Four models each wrote a generator from the same specification. We trained with seed 1. Both models used the same step-by-step prompt, greedy decoding, a limit of 2,048 new tokens and a batch size of 128 on one H100.
In a separate study of 18 adapters, gains on the training generator exceeded the average gain on the other two training
generators by 9.9 percentage points for direct answers and 28.3 for step-by-step answers.

## Result

**The base model got 273 of 2,000 questions right (13.65%). The adapter got 1,382 (69.10%).** The replies matched across decoding seeds 0, 1 and 2 for each model.

| Test set | Questions | Base | Adapter |
|---|---:|---:|---:|
| A | 500 | 21 | 266 |
| B (training generator) | 500 | 9 | 404 |
| C | 500 | 221 | 387 |
| H (held out of training) | 500 | 22 | 325 |

On the 407 solvable questions in H with at least two UTC offsets, the base model got 2 right and the adapter got 266 right. The base model reached the length limit on 1,621 replies. B never did.

## How to reproduce

Training takes about 10 minutes on one H100 in the Halo 1.3.0 image.

```bash
bash competition/gen_shift/train_worked.sh
```

Score the published adapter with `bash competition/gen_shift/eval.sh --skill tz_worked --adapter sunnyadn/qwen3-4b-tz-genshift-worked-B_s1 --seed 0 --out ft.json`. For a local run, pass the absolute path to the `checkpoint-*` subdirectory of the printed output directory. Use `--adapter none` for the base model.
Run `python competition/gen_shift/worked_score.py` to score the saved replies.

## What it builds on

We adapted the [Halo 1.3.0 Qwen3 LoRA example](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml) for [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

## Limits

Questions where the base model ran out of tokens accounted for 1,040 of the net gain of 1,109 correct answers. The test measures accuracy within that budget.

We selected B after seeing all four scores, despite 23 more errors than the base model on 640 BFCL tool-use questions. IFEval prompt-strict fell from 84.1% to 79.3% and GSM8K 8-shot strict from 92.8% to 85.3%. On zero-shot GSM8K, accuracy fell from 93.6% to 57.2% when scoring the requested boxed answer and from 80.8% to 78.8% when scoring the last number. The scorer found no parseable boxed number in 34.6% of B’s replies. MMLU did not finish.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @sunnyadn, 2026-12-13
