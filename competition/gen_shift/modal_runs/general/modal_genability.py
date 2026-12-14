"""General-ability check (base vs B_s1) on Modal, port of results_genability/arc. Stages: prep (CPU: datasets,
BFCL prompts), gpu (H100: vLLM + harness/run_modal.sh), score (CPU: bfcl evaluate + summarize.py).
Writes only under /mnt/v/genability and the HF cache; never touches /mnt/v/out."""
import os
import subprocess
import threading
import time

import modal

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness")
app = modal.App("genability-bs1")
vol = modal.Volume.from_name("halo-genshift-w", version=2)
ENV = {"HF_HOME": "/mnt/v/hf", "NLTK_DATA": "/opt/nltk_data", "TOKENIZERS_PARALLELISM": "false",
       "BFCL_PROJECT_ROOT": "/opt/bfcl_root"}
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0").entrypoint([])
    .add_local_file(os.path.join(H, "constraints.txt"), "/opt/constraints.txt", copy=True)
    .run_commands(
        "python -c 'import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)'",
        "pip freeze > /opt/freeze_before.txt",
        "pip install -c /opt/constraints.txt 'lm-eval[api,ifeval]==0.4.13' langdetect immutabledict nltk",
        "python -c \"import nltk; nltk.download('punkt', download_dir='/opt/nltk_data'); nltk.download('punkt_tab', download_dir='/opt/nltk_data')\"",
        "python -m venv /opt/bfclvenv && /opt/bfclvenv/bin/pip install -q 'bfcl-eval==2026.3.23'",
        "mkdir -p /opt/bfcl_root",
        "pip freeze > /opt/freeze_after.txt; diff /opt/freeze_before.txt /opt/freeze_after.txt || true",
        "python -c 'import vllm, torch, transformers, lm_eval; print(vllm.__version__, torch.__version__, transformers.__version__, lm_eval.__version__)'",
        "/opt/bfclvenv/bin/pip freeze | grep -i bfcl",
    )
    .run_commands("/opt/bfclvenv/bin/pip install -q soundfile && /opt/bfclvenv/bin/pip freeze > /opt/bfclvenv_freeze.txt")
    .env(ENV)
    .add_local_dir(H, "/opt/genability")
)


def sh(cmd, cwd="/opt/genability"):
    print("+", cmd, flush=True)
    return subprocess.run(["bash", "-lc", cmd], cwd=cwd).returncode


@app.function(image=image, volumes={"/mnt/v": vol}, cpu=8, memory=32768, timeout=3600, retries=0)
def prep():
    rc = sh("""set -e; mkdir -p /mnt/v/genability
python - <<'EOF'
import datasets
for p, n in [("google/IFEval", None), ("openai/gsm8k", "main"), ("cais/mmlu", "all")]:
    d = datasets.load_dataset(p, n); print(p, n, {k: len(v) for k, v in d.items()})
EOF
ls /mnt/v/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554
/opt/bfclvenv/bin/python /opt/genability/bfcl_prep.py /mnt/v/genability/bfcl_prompts.jsonl \
  simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple
wc -l /mnt/v/genability/bfcl_prompts.jsonl; sha256sum /mnt/v/genability/bfcl_prompts.jsonl""")
    vol.commit()
    return rc


@app.function(image=image, volumes={"/mnt/v": vol}, gpu="H100", cpu=16, memory=65536, timeout=70 * 60, retries=0)
def gpu(models: str, limit: int, run: str, adapters: str, tasks: str, par: int):
    out = f"/mnt/v/genability/runs/{run}"
    os.makedirs(out, exist_ok=True)
    stop = False

    def committer():
        while not stop:
            time.sleep(60)
            try:
                vol.commit()
            except Exception as e:  # noqa
                print("commit err", e, flush=True)
    th = threading.Thread(target=committer, daemon=True); th.start()
    t0 = time.time()
    rc = sh(f"bash /opt/genability/run_modal.sh {models} {limit} {out} '{adapters}' {tasks} {par} 2>&1 | tee -a {out}/driver.log")
    stop = True
    print(f"GPU function wall {time.time() - t0:.0f}s", flush=True)
    vol.commit()
    return rc


@app.function(image=image, volumes={"/mnt/v": vol}, cpu=8, memory=32768, timeout=3600, retries=0)
def score(run: str, models: str):
    R = f"/mnt/v/genability/runs/{run}"
    vol.reload()
    for m in models.split(","):
        sh(f"""cd /tmp && /opt/bfclvenv/bin/bfcl evaluate --model Qwen/Qwen3-4B-Instruct-2507-FC \
  --test-category simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,live_multiple \
  --result-dir {R}/{m}/bfcl_result --score-dir {R}/{m}/bfcl_score > {R}/{m}/bfcl_score.log 2>&1; echo {m} rc=$?; tail -3 {R}/{m}/bfcl_score.log""")
    sh(f"python /opt/genability/summarize.py {R} {models} {R}/summary.json | tee {R}/summary_table.md")
    vol.commit()


@app.local_entrypoint()
def main(stage: str, models: str = "base,B_s1", limit: int = 0, run: str = "full",
         adapters: str = "B_s1=/mnt/v/out/B_s1_worked", tasks: str = "ifeval,gsm8k,bfcl,mmlu,gsm8kboxed", par: int = 1):
    if stage == "prep":
        print("rc", prep.remote())
    elif stage == "gpu":
        print("rc", gpu.remote(models, limit, run, adapters, tasks, par))
    elif stage == "score":
        score.remote(run, models)
