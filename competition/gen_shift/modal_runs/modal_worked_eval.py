"""Step-by-step eval: base and B_s1, seeds 0-2, in parallel containers (one H100 each). Fails loudly."""
import os
import subprocess

import modal

WT = os.path.realpath(os.path.join(os.path.dirname(__file__), "../../.."))
app = modal.App("genshift-worked-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/v/hf", "TMPDIR": "/mnt/v/tmp", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(WT, "/workspace", ignore=[".git", "**/__pycache__", "competition/gen_shift/work", ".venv"])
)
vol = modal.Volume.from_name("halo-genshift-w", version=2)


@app.function(image=image, volumes={"/mnt/v": vol}, gpu="H100", cpu=8, memory=65536, timeout=5400, retries=0)
def one(job):
    name, adapter, seed = job
    out = f"/mnt/v/out/worked_{name}_seed{seed}.json"
    extra = " --train-gen B --train-seed 1" if name != "base" else ""
    cmd = (f"set -o pipefail; rm -f {out}; bash competition/gen_shift/eval.sh --skill tz_worked --max-new-tokens 2048 "
           f"--adapter {adapter} --seed {seed} --name {name}{extra} --out {out} 2>&1 | grep -v Warning | tail -6")
    rc = subprocess.run(["bash", "-lc", cmd], cwd="/workspace").returncode
    vol.commit()
    return out, rc


@app.local_entrypoint()
def main(seeds: str = "1", models: str = "base,B_s1"):
    jobs = [(m, "none" if m == "base" else "/mnt/v/out/B_s1_worked", int(s))
            for s in seeds.split(",") for m in models.split(",")]
    for out, rc in one.map(jobs):
        print("RESULT", out, "rc", rc)
