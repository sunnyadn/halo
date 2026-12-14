"""Repeat the step-by-step evaluation from a clean public checkout, with the public adapter."""
from pathlib import Path
import modal

app = modal.App("genshift-public-repeat")
vol = modal.Volume.from_name("genshift-public-repeat-02",create_if_missing=True,version=2)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
         .entrypoint([])
         .env({"PYTHONPATH":"/workspace","HF_HOME":"/tmp/hf","HALO_IN_CONTAINER":"1","HF_HUB_DISABLE_XET":"1"})
         .add_local_dir("clean/competition/gen_shift","/workspace/competition/gen_shift"))
B = "sunnyadn/qwen3-4b-tz-genshift-worked-B_s1"
REV = "f364f36543ab859e2d1170f24714d896840562cc"
def evaluate(seed,adapter):
    import json, subprocess, shutil, os
    out="ft.json" if adapter!= "none" else "base.json"
    name=f"worked_{'base' if adapter=='none' else 'B_s1'}_seed{seed}"
    cmd = ["bash","competition/gen_shift/eval.sh","--skill","tz_worked","--adapter",adapter,"--seed",str(seed),"--out",out]
    print(name,cmd,flush=True)
    rc=subprocess.run(cmd,cwd="/workspace").returncode
    snapshots=Path("/tmp/hf/hub/models--"+B.replace("/","--")+"/snapshots")
    revisions=[p.name for p in snapshots.glob("*")]
    record=dict(cmd=cmd,rc=rc,adapter_snapshots=revisions)
    if rc==0:
        shutil.copyfile("/workspace/competition/gen_shift/"+out,"/results/"+name+".json")
    Path("/results/"+name+".status").write_text(json.dumps(record))
    vol.commit()
    print(name,record,flush=True)
    return record

@app.function(image=image,volumes={"/results":vol},gpu="H100",cpu=8,memory=65536,timeout=2160,retries=0,max_containers=2)
def base(seed):
    return evaluate(seed,"none")

@app.function(image=image,volumes={"/results":vol},gpu="H100",cpu=8,memory=65536,timeout=1300,retries=0,max_containers=2)
def adapter(seed):
    return evaluate(seed,B)

@app.local_entrypoint()
def main():
    jobs=[fn.spawn(seed) for seed in [0,2] for fn in [base,adapter]]
    result=[]
    for job in jobs:
        try:
            result.append(job.get())
        except Exception as exc:
            print(type(exc).__name__,flush=True)
    assert len(result)==4 and all(r["rc"]==0 for r in result)
    assert sum(REV in r["adapter_snapshots"] for r in result)==2
