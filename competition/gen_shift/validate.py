"""Run one generator, check every item against the reference solver, keep clean items, report rates.
Writes <out>/items.jsonl (answers replaced by the reference's canonical form), rejected.jsonl and report.json.
The generator runs twice in a fresh subprocess (determinism check) with host zoneinfo disabled."""

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from skills import get_skill, write_json, write_jsonl

HERE = Path(__file__).resolve().parent
KILL_LINE_DISAGREEMENT = 0.20


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_generator(path, n, seed, kwargs, timeout, hashseed="0"):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "items.json"
        # not -I: -I implies -E, which drops PYTHONHASHSEED and PYTHONTZPATH; env is built from scratch here instead
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONTZPATH": "", "PYTHONHASHSEED": hashseed, "HOME": td}
        cmd = [sys.executable, "-s", "-P", str(HERE / "_gen_runner.py"), str(Path(path).resolve()), str(n), str(seed),
               json.dumps(kwargs), str(out)]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise SystemExit(f"generator failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
        raw = out.read_bytes()
        return json.loads(raw), hashlib.sha256(raw).hexdigest(), time.time() - t0


def check_items(skill, items):
    """Return (clean, rejected, counts). Order of checks: shape, problem, answer, prompt, duplicate."""
    clean, rejected, counts, seen = [], [], collections.Counter(), set()
    for idx, it in enumerate(items):
        status, detail, canon = "ok", "", None
        if not isinstance(it, dict) or not {"prompt", "problem", "answer"} <= set(it) or not isinstance(it.get("prompt"), str):
            status = "bad_item_shape"
        else:
            try:
                skill.validate_problem(it["problem"])
                canon = skill.solve(it["problem"])
            except (ValueError, KeyError, TypeError) as exc:
                status, detail = "bad_problem", str(exc)
            if status == "ok":
                try:
                    if skill.normalize_answer(it["answer"]) != skill.normalize_answer(canon):
                        status, detail = "answer_mismatch", f"reference {canon}"
                except (ValueError, KeyError, TypeError) as exc:
                    status, detail = "bad_answer_format", str(exc)
            if status == "ok":
                errs = skill.prompt_problems(it["prompt"], it["problem"])
                if errs:
                    status, detail = "bad_prompt", "; ".join(errs)
            if status == "ok":
                key = skill.problem_key(it["problem"])
                if key in seen:
                    status = "duplicate"
                seen.add(key)
        counts[status] += 1
        if status == "ok":
            clean.append({"idx": idx, "key": skill.problem_key(it["problem"]), "prompt": it["prompt"],
                          "problem": it["problem"], "answer": canon, "tags": skill.item_tags(it["problem"], canon)})
        else:
            rejected.append({"idx": idx, "status": status, "detail": detail, "item": it})
    return clean, rejected, counts


def distribution(clean):
    if not clean:
        return {}
    tags = [c["tags"] for c in clean]
    out = {}
    for k in tags[0]:
        vals = [t[k] for t in tags]
        if isinstance(vals[0], bool):
            out[f"frac_{k}"] = round(sum(vals) / len(vals), 4)
        else:
            out[f"hist_{k}"] = dict(sorted(collections.Counter(vals).items()))
    if "participants" in clean[0]["problem"]:
        out["n_zones"] = len({p["zone"] for c in clean for p in c["problem"]["participants"]})
        out["n_years"] = len({c["problem"]["date"][:4] for c in clean})
    return out


def spec_minimums(dist) -> dict:
    """Section-6 minimums of spec_tz.md (informational; not part of the kill line)."""
    if "frac_offset_change_near" not in dist:
        return {}
    return {
        "offset_change_near>=0.30": dist["frac_offset_change_near"] >= 0.30,
        "0.05<=no_slot<=0.25": 0.05 <= dist["frac_no_slot"] <= 0.25,
        ">=3 participant counts": len(dist["hist_n_participants"]) >= 3,
        ">=3 durations": len(dist["hist_duration_min"]) >= 3,
        ">=25 zones": dist["n_zones"] >= 25,
        ">=2 years": dist["n_years"] >= 2,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="tz")
    ap.add_argument("--gen", required=True, help="generator .py file")
    ap.add_argument("--gen-kwargs", default="{}", help="extra JSON kwargs for generate() (example generator only)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    skill = get_skill(args.skill)
    kwargs = json.loads(args.gen_kwargs)

    items, h1, secs = run_generator(args.gen, args.n, args.seed, kwargs, args.timeout)
    # second run under another hash seed: output must not depend on set/dict-of-str iteration order (requirement 3)
    _, h2, _ = run_generator(args.gen, args.n, args.seed, kwargs, args.timeout, hashseed="12345")
    if not isinstance(items, list):
        raise SystemExit("generate() did not return a list")
    clean, rejected, counts = check_items(skill, items)
    for c in clean:
        c.update(gen=args.name, seed=args.seed)
    total = len(items)
    unconfirmed = counts["bad_item_shape"] + counts["bad_problem"] + counts["bad_answer_format"] + counts["answer_mismatch"]
    checkable = total - counts["bad_item_shape"] - counts["bad_problem"]
    dist = distribution(clean)
    report = {
        "skill": skill.SKILL, "gen": args.name, "gen_file": str(Path(args.gen).resolve()),
        "gen_sha256": file_sha256(args.gen), "gen_kwargs": kwargs, "seed": args.seed, "n_requested": args.n,
        "n_returned": total, "deterministic": h1 == h2, "seconds": round(secs, 2), "counts": dict(counts),
        # kill line 1 uses disagreement_rate: every item whose answer could not be confirmed by the reference
        "disagreement_rate": round(unconfirmed / total, 4) if total else 1.0,
        "answer_mismatch_rate_among_checkable": round(counts["answer_mismatch"] / checkable, 4) if checkable else None,
        "dropped_rate": round(1 - len(clean) / total, 4) if total else 1.0,
        "n_clean": len(clean), "distribution": dist, "spec_minimums": spec_minimums(dist),
    }
    out = Path(args.out)
    write_jsonl(out / "items.jsonl", clean)
    write_jsonl(out / "rejected.jsonl", rejected)
    write_json(out / "report.json", report)
    flag = "OVER kill-line threshold" if report["disagreement_rate"] > KILL_LINE_DISAGREEMENT else "ok"
    print(f"[{args.name} seed={args.seed}] n={total} clean={len(clean)} disagreement={report['disagreement_rate']:.3f} "
          f"({flag}) deterministic={report['deterministic']} counts={dict(counts)}")
    if not report["deterministic"]:
        print("WARNING: generator output differs between two runs with the same seed", file=sys.stderr)
    if total != args.n:
        print(f"WARNING: asked for {args.n} items, got {total}", file=sys.stderr)


if __name__ == "__main__":
    main()
