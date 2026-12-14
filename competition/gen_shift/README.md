# Meeting scheduling across time zones

The submission uses **B_s1 with step-by-step answers**. Run the following commands from this directory inside the Halo 1.3.0 image.

```bash
bash train_worked.sh
bash eval.sh --skill tz_worked --adapter none --seed 0 --out base.json
bash eval.sh --skill tz_worked --adapter sunnyadn/qwen3-4b-tz-genshift-worked-B_s1 --seed 0 --out ft.json
```

Each evaluation uses 500 questions per generator. Add `--check-inputs` to verify the four test sets without loading the model. To check the saved answers on a CPU, run `python worked_score.py`. See [Modal scripts](modal_runs/) and [generator records](generators/PROVENANCE.md).

The direct-answer comparison uses `train.sh` and `eval.sh` without `--skill tz_worked`. Use `python paired_score.py` to check its [measurements](measurements/).

- Base model: Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554, bf16.
- Decoding: greedy, max 2048 new tokens for B and 1024 for direct answers, batch size 128 (the default; prompts sorted by length). Greedy decoding makes no random draws. `--temperature/--top_p/--top_k` turn sampling on;
  a sampled run is reproducible for a given seed.
- Scoring: exact match of the JSON answer against a deterministic reference solver (`eval.py`, `reference.py`).
- The study's evaluations ran on an NVIDIA RTX PRO 6000 Blackwell Server Edition (base and one adapter repeated on an
  A100-PCIE-40GB), about 3 minutes for the base model and 3.5 minutes per adapter. The submitted adapter and the base
  model were scored for the submission on one H100 (Modal).
- Expect a few items per 500 to change on another GPU type or another batch size: greedy decoding in bf16 flips
  near-tied tokens. On one GPU, base on set C scored 256/500 at batch 128 and 259/500 at batch 1; an A100 and an
  RTX PRO 6000 gave word-for-word identical replies on about 80% of items.

Both training scripts print a new output directory under `/tmp`. They replace only the input and output paths in the Halo configs.

## Regenerating the data

`gen_data.sh` rebuilds every item set from the generators with the current Python; `run_pilot.sh` is the original
end-to-end runbook. Both need Python 3.12 and `tzdata==2026.6` (IANA 2026f), as pinned in `pyproject.toml`, for
example `uv run --python 3.12 --with tzdata==2026.6 bash gen_data.sh`. Tests: `python -m pytest tests` in the same
environment.
