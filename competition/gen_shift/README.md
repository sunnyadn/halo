# gen_shift: evaluation

One command scores a model on the four eval sets (A, B, C, H; 500 items each). Run it inside the Halo 1.3.0 image from
this directory. It downloads the public base model and adapter, the four evaluation sets and the C training input for the overlap check. Add `--check-inputs` to check the files without a GPU.
The [measurement records](measurements/) explain both scores and how to replay them without a GPU.

```bash
bash eval.sh --adapter none --seed 0 --out base.json                 # base model
bash eval.sh --adapter <hf-repo-id-or-local-dir> --seed 0 --out ft.json
```

Step-by-step answers (the B_s1 adapter retrained with `train_worked.sh`) use the `tz_worked` prompt and score the final
JSON answer; the generation limit defaults to 2,048 new tokens for this skill:

```bash
bash eval.sh --skill tz_worked --adapter none --seed 1 --out base_worked.json
bash eval.sh --skill tz_worked --adapter sunnyadn/qwen3-4b-tz-genshift-worked-B_s1 --seed 1 --out worked.json
```

- Base model: Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554, bf16.
- Decoding: greedy, max 1024 new tokens, batch size 128 (the default; prompts sorted by length). Under greedy decoding
  the seed has no effect, so three seeds give three identical runs. `--temperature/--top_p/--top_k` turn sampling on;
  a sampled run is reproducible for a given seed.
- Scoring: exact match of the JSON answer against a deterministic reference solver (`eval.py`, `reference.py`).
- The study's evaluations ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition (base and one adapter repeated on an
  A100-PCIE-40GB), about 3 minutes for the base model and 3.5 minutes per adapter. The submitted adapter and the base
  model were scored for the submission on one H100 (Modal).
- Expect a few items per 500 to change on another GPU type or another batch size: greedy decoding in bf16 flips
  near-tied tokens. On one GPU, base on set C scored 256/500 at batch 128 and 259/500 at batch 1; an A100 and an
  RTX PRO 6000 gave word-for-word identical replies on about 80% of items.

`train.sh` prints a new directory under `/tmp` for the training outputs. Its generated config changes only the input and output paths.

## Regenerating the data

`gen_data.sh` rebuilds every item set from the generators with the current Python; `run_pilot.sh` is the original
end-to-end runbook. Both need Python 3.12 and `tzdata==2026.6` (IANA 2026f), as pinned in `pyproject.toml`, for
example `uv run --python 3.12 --with tzdata==2026.6 bash gen_data.sh`. Tests: `python -m pytest tests` in the same
environment.
