"""Collect per-item correctness for every model/benchmark from lm-eval sample logs and BFCL score files,
compute accuracy, diff vs base, requested SE (sqrt(p(1-p)/n)*sqrt(2), p=base) and paired SE (sd of per-item
differences / sqrt(n)), plus format-failure rates. Usage: summarize.py <run dir> <models comma> <out json>"""
import glob, json, math, os, re, sys
run, models, outp = sys.argv[1], sys.argv[2].split(","), sys.argv[3]

def samples(m, task):
    fs = sorted(glob.glob(f"{run}/{m}/lmeval/**/samples_{task}_*.jsonl", recursive=True))
    if not fs: return None
    return [json.loads(l) for l in open(fs[-1])]

def items(m):
    out, extra = {}, {}
    s = samples(m, "ifeval")
    if s:
        out["IFEval prompt-strict"] = {r["doc_id"]: float(r["prompt_level_strict_acc"]) for r in s}
        out["IFEval prompt-loose"] = {r["doc_id"]: float(r["prompt_level_loose_acc"]) for r in s}
        out["IFEval inst-strict"] = None  # instruction-level computed below
        tot = sum(len(r["inst_level_strict_acc"]) for r in s)
        extra["IFEval inst-strict"] = sum(sum(r["inst_level_strict_acc"]) for r in s) / tot
        extra["IFEval inst-loose"] = sum(sum(r["inst_level_loose_acc"]) for r in s) / tot
        extra["IFEval mean reply chars"] = sum(len(r["resps"][0][0]) for r in s) / len(s)
        del out["IFEval inst-strict"]
    s = samples(m, "gsm8k_cot_llama")
    if s:
        for flt, name in [("strict-match", "GSM8K strict"), ("flexible-extract", "GSM8K flexible")]:
            rows = [r for r in s if r["filter"] == flt]
            out[name] = {r["doc_id"]: float(r["exact_match"]) for r in rows}
        rows = [r for r in s if r["filter"] == "strict-match"]
        extra["GSM8K no 'The final answer is' rate"] = sum(r["filtered_resps"][0] == "[invalid]" for r in rows) / len(rows)
        extra["GSM8K mean reply chars"] = sum(len(r["resps"][0][0]) for r in rows) / len(rows)
    s = samples(m, "gsm8k_boxed_zeroshot")
    if s:
        for flt, name in [("boxed", "GSM8K 0-shot boxed"), ("last-number", "GSM8K 0-shot last-number")]:
            rows = [r for r in s if r["filter"] == flt]
            out[name] = {r["doc_id"]: float(r["exact_match"]) for r in rows}
        rows = [r for r in s if r["filter"] == "boxed"]
        extra["GSM8K 0-shot no \\boxed rate"] = sum(r["filtered_resps"][0] == "[invalid]" for r in rows) / len(rows)
    s = samples(m, "mmlu_cot_simpleevals")
    if s:
        out["MMLU CoT"] = {r["doc_id"]: float(r["exact_match"]) for r in s}
        extra["MMLU no 'Answer: X' rate"] = sum(r["filtered_resps"][0] == "[invalid]" for r in s) / len(s)
        extra["MMLU mean reply chars"] = sum(len(r["resps"][0][0]) for r in s) / len(s)
    # BFCL: official score files; failed ids are listed after the header line
    cats = {"simple_python": "non_live", "multiple": "non_live", "parallel": "non_live", "parallel_multiple": "non_live",
            "irrelevance": "non_live", "live_simple": "live", "live_multiple": "live"}
    for c, g in cats.items():
        sf = f"{run}/{m}/bfcl_score/Qwen_Qwen3-4B-Instruct-2507-FC/{g}/BFCL_v4_{c}_score.json"
        rf = f"{run}/{m}/bfcl_result/Qwen_Qwen3-4B-Instruct-2507-FC/{g}/BFCL_v4_{c}_result.json"
        if not os.path.exists(sf): continue
        lines = [json.loads(l) for l in open(sf)]
        failed = {r["id"]: r.get("error_type") for r in lines[1:]}
        ids = [json.loads(l)["id"] for l in open(rf)]
        out[f"BFCL {c}"] = {i: 0.0 if i in failed else 1.0 for i in ids}
        assert abs(sum(out[f"BFCL {c}"].values()) - lines[0]["correct_count"]) < 1e-9, (m, c)
        if c == "irrelevance":
            extra["BFCL irrelevance: called a tool when none fits (rate)"] = len(failed) / len(ids)
        else:
            nd = sum(1 for e in failed.values() if e and "decoder" in e)
            extra[f"BFCL {c} unparseable-output rate"] = nd / len(ids)
            extra[f"BFCL {c} wrong-call-count rate"] = sum(1 for e in failed.values() if e and "wrong_count" in e) / len(ids)
    if "BFCL simple_python" in out and "BFCL multiple" in out:
        out["BFCL simple+multiple"] = {**{("s", k): v for k, v in out["BFCL simple_python"].items()},
                                       **{("m", k): v for k, v in out["BFCL multiple"].items()}}
    nl = [f"BFCL {c}" for c in ["simple_python", "multiple", "parallel", "parallel_multiple"]]
    if all(k in out for k in nl):
        out["BFCL non-live AST (4 cats pooled)"] = {(k, i): v for k in nl for i, v in out[k].items()}
    return out, extra

res = {m: items(m) for m in models}
base = res["base"][0]
table = {}
for m in models:
    its, extra = res[m]
    table[m] = {"extra": extra, "bench": {}}
    for b, d in its.items():
        n = len(d); p = sum(d.values()) / n
        row = {"acc": p, "n": n}
        if m != "base" and b in base:
            common = [k for k in d if k in base[b]]
            assert len(common) == n == len(base[b]), (m, b, len(common), n, len(base[b]))
            pb = sum(base[b][k] for k in common) / n
            diffs = [d[k] - base[b][k] for k in common]
            md = sum(diffs) / n
            sd = math.sqrt(sum((x - md) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0
            row.update(diff=p - pb, se_requested=math.sqrt(pb * (1 - pb) / n) * math.sqrt(2),
                       se_paired=sd / math.sqrt(n), n_better=sum(x > 0 for x in diffs), n_worse=sum(x < 0 for x in diffs))
            row["flag"] = bool(row["diff"] < 0 and (abs(row["diff"]) > 0.02 or abs(row["diff"]) > 2 * row["se_requested"]
                                                    or abs(row["diff"]) > 2 * row["se_paired"]))
        table[m]["bench"][b] = row
json.dump(table, open(outp, "w"), indent=1)
benches = list(table["base"]["bench"])
print("| benchmark | " + " | ".join(models) + " |"); print("|---" * (len(models) + 1) + "|")
for b in benches:
    cells = []
    for m in models:
        r = table[m]["bench"].get(b)
        if r is None: cells.append("-"); continue
        c = f"{100*r['acc']:.1f} (n={r['n']})" if m == "base" else \
            f"{100*r['acc']:.1f} ({100*r['diff']:+.1f}; SE {100*r['se_requested']:.1f}/{100*r['se_paired']:.1f}){' **FLAG**' if r['flag'] else ''}"
        cells.append(c)
    print(f"| {b} | " + " | ".join(cells) + " |")
print()
for m in models:
    print(m, {k: round(v, 4) for k, v in table[m]["extra"].items()})
