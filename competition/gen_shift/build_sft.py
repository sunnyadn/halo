"""Turn one generator's validated items into Halo SFT chat rows (JSONL, `messages` field).
Train and eval are split by seed (train items come from a different generate() seed than every eval set); on top of
that, any train item whose problem appears in ANY generator's eval set (held-out H included) is dropped."""

import argparse
import collections

from skills import get_skill, read_jsonl, shuffled, user_message, write_json, write_jsonl


def build_rows(skill, train_items, exclude_keys, n_train):
    rows, keys, seen, dropped = [], [], set(), collections.Counter()
    for it in train_items:
        if it["key"] in exclude_keys:
            dropped["in_some_eval_set"] += 1
            continue
        if it["key"] in seen:
            dropped["duplicate_in_train"] += 1
            continue
        seen.add(it["key"])
        rows.append({
            "messages": [
                {"role": "user", "content": user_message(skill, it["prompt"])},
                {"role": "assistant", "content": skill.answer_json(it["answer"])},
            ],
        })
        keys.append(it["key"])
        if len(rows) == n_train:
            break
    return rows, keys, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", default="tz")
    ap.add_argument("--train", required=True, help="validated items.jsonl from validate.py (a train seed)")
    ap.add_argument("--eval-sets", nargs="+", required=True, help="every generator's eval items.jsonl, H included")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--out", required=True, help="output .jsonl for Halo")
    args = ap.parse_args()
    skill = get_skill(args.skill)

    train = shuffled(read_jsonl(args.train))
    eval_seeds = {it["seed"] for path in args.eval_sets for it in read_jsonl(path)}
    if eval_seeds & {it["seed"] for it in train}:
        raise SystemExit(f"train file shares a generate() seed with an eval set: {sorted(eval_seeds)}")
    exclude = {it["key"] for path in args.eval_sets for it in read_jsonl(path)}
    rows, keys, dropped = build_rows(skill, train, exclude, args.n_train)
    if len(rows) < args.n_train:
        raise SystemExit(f"only {len(rows)} usable train items (< {args.n_train}); generate more. dropped={dict(dropped)}")
    write_jsonl(args.out, rows)
    write_json(args.out.removesuffix(".jsonl") + ".meta.json", {
        "train_file": args.train, "eval_sets": args.eval_sets, "n_rows": len(rows), "dropped": dict(dropped),
        "gen": train[0]["gen"], "seed": train[0]["seed"], "keys": keys,
    })
    print(f"{args.out}: {len(rows)} rows, dropped {dict(dropped)}")


if __name__ == "__main__":
    main()
