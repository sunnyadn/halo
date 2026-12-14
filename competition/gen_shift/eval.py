"""Score one served model on every generator's eval items: greedy decoding, JSON parsed and compared exactly.
Backends: `openai` (vLLM's OpenAI-compatible server) and `fake` (reference answers corrupted on exactly the planted
share of items, for CPU plumbing tests). Raw replies go to <out>.raw.jsonl."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import time
import urllib.error
import urllib.request

from skills import shuffled, extract_answer, get_skill, read_jsonl, user_message, write_json, write_jsonl


def _pairs(values):
    out = {}
    for v in values:
        name, _, path = v.partition("=")
        if not path:
            raise SystemExit(f"expected NAME=PATH, got {v!r}")
        out[name] = path
    return out


def openai_chat(base_url, model, max_tokens, timeout):
    def call(content):
        body = json.dumps({
            "model": model, "messages": [{"role": "user", "content": content}],
            "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens, "seed": 0,
        }).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read())["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 4:
                    raise RuntimeError(f"request failed after 5 attempts: {exc}") from exc
                time.sleep(2 ** attempt)
    return call


def fake_replies(skill, items_by_gen, model, acc_by_gen):
    """Correct reference answer except on exactly round((1-acc)*n) items per generator, chosen by a hash of model+key."""
    replies = {}
    for gen, items in items_by_gen.items():
        acc = acc_by_gen[gen]
        n_wrong = round((1 - acc) * len(items))
        order = sorted(items, key=lambda it: hashlib.sha256(f"{model}|{it['key']}".encode()).hexdigest())
        wrong = {it["key"] for it in order[:n_wrong]}
        for it in items:
            text = skill.answer_json(it["answer"])
            replies[(gen, it["key"])] = '{"broken": true}' if it["key"] in wrong else f"Sure.\n{text}"
    return replies


def score(skill, items, replies_for):
    n = exact = primary = parsed = 0
    rows = []
    for it in items:
        text = replies_for(it)
        pred = extract_answer(text)
        try:
            ok = pred is not None and skill.normalize_answer(pred) == skill.normalize_answer(it["answer"])
        except ValueError:
            ok = False
        n += 1
        exact += ok
        parsed += pred is not None
        primary += pred is not None and skill.primary_field_correct(pred, it["answer"])
        rows.append({"key": it["key"], "correct": ok, "reply": text, "no_slot": it.get("tags", {}).get("no_slot")})
    out = {"n": n, "acc": exact / n, "primary_field_acc": primary / n, "parse_rate": parsed / n}
    # Secondary (Addendum 3): accuracy on solvable and no-slot items separately, and the always-"no slot" floor.
    flags = [r["no_slot"] for r in rows]
    if all(f is not None for f in flags):
        ns = [r for r in rows if r["no_slot"]]
        sv = [r for r in rows if not r["no_slot"]]
        out.update({"n_no_slot": len(ns), "acc_no_slot": sum(r["correct"] for r in ns) / len(ns) if ns else None,
                    "acc_solvable": sum(r["correct"] for r in sv) / len(sv) if sv else None,
                    "always_no_slot_floor": len(ns) / n})
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="tz")
    ap.add_argument("--model", required=True, help="served model name (LoRA module name, or the base name)")
    ap.add_argument("--train-gen", default=None, help="generator this model was trained on; omit for the base model")
    ap.add_argument("--seed", type=int, default=None, help="training seed; omit for the base model")
    ap.add_argument("--items", nargs="+", required=True, help="NAME=eval items.jsonl, one per generator (H included)")
    ap.add_argument("--limit", type=int, default=500, help="first N items of each eval set after the fixed shuffle (skills.shuffled)")
    ap.add_argument("--backend", choices=["openai", "fake"], default="openai")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--fake-acc", default="", help="fake backend: NAME=acc,... planted accuracy per eval set")
    ap.add_argument("--out", required=True, help="results JSON path")
    args = ap.parse_args()
    skill = get_skill(args.skill)
    items_by_gen = {g: shuffled(read_jsonl(p))[: args.limit] for g, p in _pairs(args.items).items()}
    short = {g: len(v) for g, v in items_by_gen.items() if len(v) < args.limit}
    if short:
        raise SystemExit(f"eval sets shorter than --limit {args.limit}: {short}; generate more eval items")

    if args.backend == "fake":
        acc = {k: float(v) for k, v in (kv.split("=") for kv in args.fake_acc.split(",") if kv)}
        replies = fake_replies(skill, items_by_gen, args.model, acc)
    else:
        call = openai_chat(args.base_url, args.model, args.max_tokens, args.timeout)
        jobs = [(g, it) for g, its in items_by_gen.items() for it in its]
        with cf.ThreadPoolExecutor(args.concurrency) as pool:
            texts = list(pool.map(lambda job: call(user_message(skill, job[1]["prompt"])), jobs))
        replies = {(g, it["key"]): t for (g, it), t in zip(jobs, texts)}

    scores, raw = {}, []
    for g, items in items_by_gen.items():
        scores[g], rows = score(skill, items, lambda it, g=g: replies[(g, it["key"])])
        raw += [{"test_gen": g, **r} for r in rows]
        print(f"{args.model} on {g}: acc={scores[g]['acc']:.3f} primary={scores[g]['primary_field_acc']:.3f} "
              f"parse={scores[g]['parse_rate']:.3f} (n={scores[g]['n']})")
    write_json(args.out, {"model": args.model, "train_gen": args.train_gen, "seed": args.seed,
                          "skill": skill.SKILL, "backend": args.backend, "max_tokens": args.max_tokens,
                          "scores": scores})
    write_jsonl(args.out.removesuffix(".json") + ".raw.jsonl", raw)


if __name__ == "__main__":
    main()
