"""Send prebuilt BFCL prompts to a vLLM OpenAI server (/v1/completions, the same endpoint bfcl-eval's OSS handler uses),
greedy, and write bfcl-eval result files: <out>/Qwen_Qwen3-4B-Instruct-2507-FC/<group>/BFCL_v4_<cat>_result.json."""
import argparse, json, os, time, urllib.request, concurrent.futures as cf
ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
ap.add_argument("--max-tokens", type=int, default=4096); ap.add_argument("--concurrency", type=int, default=64)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.prompts)]
if a.limit:
    seen = {}
    rows = [r for r in rows if seen.setdefault(r["category"], []).append(1) or len(seen[r["category"]]) <= a.limit]

def call(r):
    body = json.dumps({"model": a.model, "prompt": r["prompt"], "temperature": 0.0, "max_tokens": a.max_tokens,
                       "seed": 0}).encode()
    req = urllib.request.Request(a.base_url + "/completions", data=body, headers={"Content-Type": "application/json"})
    for att in range(5):
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=3600) as resp:
                d = json.loads(resp.read())
            return {"id": r["id"], "result": d["choices"][0]["text"], "finish_reason": d["choices"][0].get("finish_reason"),
                    "input_token_count": d["usage"]["prompt_tokens"], "output_token_count": d["usage"]["completion_tokens"],
                    "latency": time.time() - t}
        except Exception as e:
            if att == 4:
                return {"id": r["id"], "result": f"Error during inference: {e}"}
            time.sleep(2 ** att)

with cf.ThreadPoolExecutor(a.concurrency) as ex:
    res = list(ex.map(call, rows))
by = {}
for r, o in zip(rows, res):
    by.setdefault((r["group"], r["category"]), []).append(o)
for (g, c), lst in by.items():
    d = os.path.join(a.out, "Qwen_Qwen3-4B-Instruct-2507-FC", g); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"BFCL_v4_{c}_result.json"), "w") as f:
        for o in lst: f.write(json.dumps(o) + "\n")
    print(a.model, c, len(lst), "len_cut", sum(o.get("finish_reason") == "length" for o in lst), flush=True)
