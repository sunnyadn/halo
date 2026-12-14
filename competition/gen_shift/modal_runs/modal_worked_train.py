"""Historical run only. The script name was updated from train.sh to train_worked.sh.
This wrapper uses the old output path. Run train_worked.sh directly to reproduce."""
import os
import subprocess

import modal

WT = os.path.realpath(os.path.join(os.path.dirname(__file__), "../../.."))
app = modal.App("genshift-worked-train")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/v/hf", "TMPDIR": "/mnt/v/tmp", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(WT, "/workspace", ignore=[".git", "**/__pycache__", "competition/gen_shift/work", ".venv"])
)
vol = modal.Volume.from_name("halo-genshift-w", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/v": vol}, gpu="H100", cpu=8, memory=65536, timeout=3600, retries=0)
def train():
    # This run used the old work/ directory. train_worked.sh now prints a path under /tmp.
    cmd = ("set -euo pipefail; mkdir -p /mnt/v/tmp /mnt/v/out; bash competition/gen_shift/train_worked.sh > /mnt/v/out/train_B_s1.log 2>&1; "
           "ck=$(ls -d competition/gen_shift/work/checkpoints_worked/B_s1/checkpoint-* | tail -1); echo ckpt $ck; "
           "rm -rf /mnt/v/out/B_s1_worked && cp -r $ck /mnt/v/out/B_s1_worked && ls /mnt/v/out/B_s1_worked; "
           "grep -a train_runtime /mnt/v/out/train_B_s1.log | tail -1")
    rc = subprocess.run(["bash", "-lc", cmd], cwd="/workspace").returncode
    vol.commit()
    return rc


@app.local_entrypoint()
def main():
    print("rc", train.remote())
