"""One-command eval with transformers+peft (no vLLM): same items, prompt text and scoring (eval.score) as eval.py,
chat template applied as vLLM's chat endpoint does. Greedy by default; --seed matters only with --temperature > 0.
Usage: python eval_hf.py --adapter <local dir | HF repo id | none> --seed 0 --out results.json"""

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval as pilot_eval  # noqa: E402  (scoring: eval.score)
from skills import get_skill, read_jsonl, shuffled, user_message, write_json, write_jsonl  # noqa: E402

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_items(data_dir: Path, sets, limit: int):
    from inputs_hf import eval_path
    by_set = {}
    for g in sets:
        items = shuffled(read_jsonl(eval_path(g, data_dir)))[:limit]
        if len(items) < limit:
            raise SystemExit(f"eval set {g} has {len(items)} items, fewer than --limit {limit}")
        by_set[g] = items
    return by_set


def render(tok, skill, prompt: str) -> str:
    """vLLM chat endpoint for this model: chat template, one user message, generation prompt appended."""
    return tok.apply_chat_template([{"role": "user", "content": user_message(skill, prompt)}],
                                   tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default="none", help="PEFT LoRA adapter: local dir or HF repo id; 'none' = base model")
    ap.add_argument("--seed", type=int, default=0, help="decoding seed (no effect under greedy decoding)")
    ap.add_argument("--out", required=True, help="results JSON path (per-item rows also go to <out>.raw.jsonl)")
    ap.add_argument("--name", default=None, help="model label in the output (default: adapter dir name or 'base')")
    ap.add_argument("--base-model", default=BASE_MODEL)
    ap.add_argument("--revision", default=BASE_REVISION, help="base model revision (pinned)")
    ap.add_argument("--adapter-revision", default=None, help="adapter revision when --adapter is an HF repo id")
    ap.add_argument("--train-gen", default=None,
                    help="label only: generator the adapter was trained on (matrix.py keys results by it)")
    ap.add_argument("--train-seed", type=int, default=None, help="label only: the adapter's training seed")
    ap.add_argument("--skill", default="tz")
    ap.add_argument("--data-dir", default=str(HERE / "data"), help="holds <SET>/eval/items.jsonl")
    ap.add_argument("--sets", nargs="+", default=["A", "B", "C", "H"])
    ap.add_argument("--limit", type=int, default=500, help="first N items per set after the fixed shuffle")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default 1024 for tz, 2048 for tz_worked")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default, as in the pilot)")
    ap.add_argument("--top_p", "--top-p", dest="top_p", type=float, default=1.0)
    ap.add_argument("--top_k", "--top-k", dest="top_k", type=int, default=20,
                    help="used only when sampling; 20 = the model's generation_config.json value, which vLLM also "
                         "applies to chat requests that do not set top_k")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default="sdpa", help="attn_implementation passed to from_pretrained")
    ap.add_argument("--check-inputs", action="store_true", help="verify the inputs without loading a model")
    args = ap.parse_args()
    by_set = load_items(Path(args.data_dir), args.sets, args.limit)
    training = None
    if args.skill == "tz":
        from paired_score import training_fingerprints
        training = training_fingerprints(os.environ.get("GENSHIFT_C_TRAIN"))
    if args.check_inputs:
        print("Verified inputs", {g: len(items) for g, items in by_set.items()})
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    t_start = time.time()
    seed_everything(args.seed)
    skill = get_skill(args.skill)
    if args.max_new_tokens is None:
        args.max_new_tokens = 2048 if args.skill == "tz_worked" else 1024

    tok = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, revision=args.revision,
                                                 dtype=getattr(torch, args.dtype), attn_implementation=args.attn)
    # Replace the model's generation_config.json defaults (do_sample=True, temperature 0.7, top_p 0.8, top_k 20): in
    # transformers 5, unset generate() options are filled from model.generation_config, so it must hold our values.
    base_gc = model.generation_config
    greedy = args.temperature <= 0
    eos = base_gc.eos_token_id if base_gc.eos_token_id is not None else tok.eos_token_id
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                      bos_token_id=base_gc.bos_token_id)
    if greedy:
        gc = GenerationConfig(do_sample=False, **gen_kwargs)
    else:
        gc = GenerationConfig(do_sample=True, temperature=args.temperature, top_p=args.top_p,
                              top_k=max(args.top_k, 0), **gen_kwargs)  # top_k 0 = off
    model.generation_config = gc
    adapter = None if args.adapter.lower() in ("", "none", "base") else args.adapter
    peft_version = None
    if adapter:
        import peft
        from peft import PeftModel
        peft_version = peft.__version__
        model = PeftModel.from_pretrained(model, adapter, revision=args.adapter_revision)  # kept unmerged, like vLLM
    model.to(args.device).eval()
    t_loaded = time.time()

    # Jobs sorted by prompt length (then set, key) so batches have little padding; the order is deterministic, which a
    # seeded sampled run needs to reproduce.
    jobs = []
    for g, items in by_set.items():
        for it in items:
            text = render(tok, skill, it["prompt"])
            ids = tok(text, add_special_tokens=False)["input_ids"]
            jobs.append({"set": g, "key": it["key"], "ids": ids})
    jobs.sort(key=lambda j: (-len(j["ids"]), j["set"], j["key"]))

    out_by = {}
    n_batches = (len(jobs) + args.batch_size - 1) // args.batch_size
    for b in range(n_batches):
        batch = jobs[b * args.batch_size:(b + 1) * args.batch_size]
        enc = tok.pad({"input_ids": [j["ids"] for j in batch]}, padding=True, return_tensors="pt")
        enc = {k: v.to(args.device) for k, v in enc.items()}
        with torch.inference_mode():
            gen = model.generate(**enc, generation_config=gc)
        new = gen[:, enc["input_ids"].shape[1]:].tolist()
        for j, seq in zip(batch, new):
            # tokens up to and including the first EOS / pad; vLLM likewise stops at the first stop token
            stop = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
            n = next((i + 1 for i, t in enumerate(seq) if t in stop), len(seq))
            hit_stop = n <= len(seq) and seq[n - 1] in stop
            out_by[(j["set"], j["key"])] = {
                "reply": tok.decode(seq[:n], skip_special_tokens=True),
                "n_prompt_tokens": len(j["ids"]),
                "n_new_tokens": n,
                "truncated": not hit_stop and n >= args.max_new_tokens,
            }
        print(f"batch {b + 1}/{n_batches} size={len(batch)} prompt_len={len(batch[0]['ids'])} "
              f"max_new={max(out_by[(j['set'], j['key'])]['n_new_tokens'] for j in batch)} "
              f"elapsed={time.time() - t_loaded:.0f}s", flush=True)
    t_gen = time.time()

    scores, raw = {}, []
    a = Path(adapter.rstrip("/")) if adapter else None
    name = args.name or ("base" if a is None else a.parent.name if a.name == "final" or a.name.startswith("checkpoint-")
                         else a.name)
    for g, items in by_set.items():
        scores[g], rows = pilot_eval.score(skill, items, lambda it, g=g: out_by[(g, it["key"])]["reply"])
        for r in rows:
            extra = out_by[(g, r["key"])]
            raw.append({"test_gen": g, **r, "n_new_tokens": extra["n_new_tokens"], "truncated": extra["truncated"]})
        scores[g]["n_correct"] = sum(r["correct"] for r in rows)
        scores[g]["n_truncated"] = sum(out_by[(g, r["key"])]["truncated"] for r in rows)
        print(f"{name} on {g}: acc={scores[g]['acc']:.3f} ({scores[g]['n_correct']}/{scores[g]['n']}) "
              f"primary={scores[g]['primary_field_acc']:.3f} parse={scores[g]['parse_rate']:.3f} "
              f"truncated={scores[g]['n_truncated']}", flush=True)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device.startswith("cuda") else None
    result = {
        "model": name, "adapter": adapter, "train_gen": args.train_gen, "seed": args.train_seed,  # training labels (matrix.py)
        "skill": skill.SKILL, "backend": "hf-transformers", "max_tokens": args.max_new_tokens,
        "scores": scores,
        "decoding": {
            "seed": args.seed, "greedy": greedy,
            "temperature": 0.0 if greedy else args.temperature,
            "top_p": 1.0 if greedy else args.top_p,
            "top_k": None if greedy else max(args.top_k, 0),
            "generation_config": gc.to_diff_dict(),
            "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
            "seed_note": ("greedy decoding (temperature 0): argmax at every step, no random draws, so the seed has no "
                          "effect; repeated runs with any seed are expected to give identical outputs on the same "
                          "hardware and batch size" if greedy else
                          "sampling: python/numpy/torch/CUDA seeded once before generation; batches run in a fixed "
                          "order, so the same seed, batch size and hardware reproduce the same outputs"),
        },
        "prompt": {"chat_template": "tokenizer.apply_chat_template, single user message, add_generation_prompt=True, "
                                    "tokenized with add_special_tokens=False (as vLLM's chat endpoint)",
                   "padding": "left", "user_message": "skills.user_message (prompt + skill.FORMAT_INSTRUCTION)"},
        "items": {"sets": args.sets, "limit": args.limit, "order": "skills.shuffled (sha256 'order-v1|key')",
                  "data_dir": str(args.data_dir)},
        "env": {"base_model": args.base_model, "revision": args.revision, "dtype": args.dtype, "attn": args.attn,
                "gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__,
                "peft": peft_version, "python": platform.python_version()},
        "timing_s": {"load": round(t_loaded - t_start, 1), "generate": round(t_gen - t_loaded, 1),
                     "total": round(time.time() - t_start, 1)},
        "predictions": raw,
    }
    if args.skill == "tz":
        from paired_score import report
        report(result, by_set, training, strict=True)
    write_json(args.out, result)
    write_jsonl(args.out.removesuffix(".json") + ".raw.jsonl", raw)
    print(f"wrote {args.out}; total {result['timing_s']['total']}s on {gpu}", flush=True)


if __name__ == "__main__":
    main()
