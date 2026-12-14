# How we ran the direct-answer model on Modal

This is a record of the original run on one H100. We removed the local checkout path and an internal budget note. The first script trained C and scored both models with decoding seed 0. The second used the same volume to score both models with seeds 1 and 2.

**Use [train.sh](../train.sh) and [eval.sh](../eval.sh) for reproduction.** The old scripts below looked for checkpoints under `competition/gen_shift/work/checkpoints/C_s1`. The current training command prints a unique directory under `/tmp` for each run. The original volume no longer exists.

## modal_retrain.py

```python
"""Retrain C_s1 with the submission's own train.sh, then score base and the retrained adapter with eval.sh.
modal run modal_retrain.py   (one H100, no retries)"""
import os
import subprocess

import modal

WT = "<local checkout>"
app = modal.App("genshift-retrain")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/v/hf", "TMPDIR": "/mnt/v/tmp", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(WT, "/workspace", ignore=[".git", "**/__pycache__", "competition/gen_shift/work", ".venv"])
)
vol = modal.Volume.from_name("halo-genshift", create_if_missing=True, version=2)


def sh(cmd):
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd="/workspace").returncode


@app.function(image=image, volumes={"/mnt/v": vol}, gpu="H100", cpu=8, memory=65536, timeout=3600, retries=0)
def run():
    sh("mkdir -p /mnt/v/tmp /mnt/v/out && nvidia-smi --query-gpu=name --format=csv,noheader && git --version || true")
    rc = sh("bash competition/gen_shift/train.sh 2>&1 | tee /mnt/v/out/train.log | "
            "grep -E --line-buffered \"'loss'|train_runtime|Error|Traceback|OK|FAILED|Saving\" | tail -80")
    vol.commit()
    if rc:
        return f"train rc {rc}"
    sh("ls -R competition/gen_shift/work/checkpoints | head -40; "
       "rm -rf /mnt/v/out/C_s1_retrain && cp -r $(ls -d competition/gen_shift/work/checkpoints/C_s1/checkpoint-* | tail -1) /mnt/v/out/C_s1_retrain")
    vol.commit()
    sh("bash competition/gen_shift/eval.sh --adapter none --seed 0 --name base --out /mnt/v/out/base.json 2>&1 | tail -15")
    vol.commit()
    sh("bash competition/gen_shift/eval.sh --adapter /mnt/v/out/C_s1_retrain --seed 0 --name C_s1_retrain "
       "--train-gen C --train-seed 1 --out /mnt/v/out/C_s1_retrain.json 2>&1 | tail -15")
    vol.commit()
    return "done"


@app.local_entrypoint()
def main():
    print(run.remote())
```

## modal_seeds.py

```python
"""Seeds 1 and 2 of eval.sh for base and the retrained C_s1 (seed 0 ran in modal_retrain.py). Fails loudly."""
import os
import subprocess

import modal

WT = "<local checkout>"
app = modal.App("genshift-seeds")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/v/hf", "TMPDIR": "/mnt/v/tmp", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(WT, "/workspace", ignore=[".git", "**/__pycache__", "competition/gen_shift/work", ".venv"])
)
vol = modal.Volume.from_name("halo-genshift", version=2)


@app.function(image=image, volumes={"/mnt/v": vol}, gpu="H100", cpu=8, memory=65536, timeout=3600, retries=0)
def run():
    rcs = {}
    for seed in (1, 2):
        for name, adapter in (("base", "none"), ("C_s1_retrain", "/mnt/v/out/C_s1_retrain")):
            out = f"/mnt/v/out/{name}_seed{seed}.json"
            extra = " --train-gen C --train-seed 1" if name != "base" else ""
            cmd = (f"set -o pipefail; rm -f {out}; bash competition/gen_shift/eval.sh --adapter {adapter} --seed {seed} "
                   f"--name {name}{extra} --out {out} 2>&1 | tail -5")
            rcs[out] = subprocess.run(["bash", "-lc", cmd], cwd="/workspace").returncode
            vol.commit()
    return rcs


@app.local_entrypoint()
def main():
    print(run.remote())
```
