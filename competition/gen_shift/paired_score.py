"""Recompute direct-answer scores from saved replies and the submitted C_s1 training input."""
import argparse
import hashlib
import http.client
import json
import os
from inputs_hf import DATA, INPUT_HASH, TRAIN, checked, eval_path, fetch
from pathlib import Path

import eval as evaluation
from build_sft import build_rows
from skills import get_skill, read_jsonl, shuffled

ROOT = Path(__file__).resolve().parent
SFT_HASH = "ff26b043e91585f03a0e5a90a7c4b3746b469adf6af938192c5b6c549d83dec9"


def fingerprint(item):
    """Keep all problem fields and participant order. Ignore only names."""
    p = dict(item["problem"])
    p["participants"] = [{k: v for k, v in a.items() if k != "name"} for a in p["participants"]]
    return json.dumps(p, sort_keys=True)


def training_fingerprints(path=None):
    data = checked(Path(path) if path else fetch(DATA, TRAIN, INPUT_HASH), INPUT_HASH)
    items = shuffled([json.loads(line) for line in data.splitlines()])
    rows, keys, _ = build_rows(get_skill("tz"), items, set(), 2000)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    if len(rows) != 2000 or hashlib.sha256(raw).hexdigest() != SFT_HASH:
        raise ValueError("SFT checksum mismatch")
    used = set(keys)
    return {fingerprint(x) for x in items if x["key"] in used}


def count(by_set, predictions, training):
    replies = {(p["test_gen"], p["key"]): p["reply"] for p in predictions}
    expected = {(g, x["key"]) for g, items in by_set.items() for x in items}
    if replies.keys() != expected or len(replies) != len(predictions) or len(expected) != sum(map(len, by_set.values())):
        raise ValueError("missing, duplicate or unexpected predictions")
    result = {}
    for g, items in by_set.items():
        keep = [fingerprint(x) not in training for x in items]
        _, rows = evaluation.score(get_skill("tz"), items, lambda x, group=g: replies[group, x["key"]])
        result[g] = [sum(r["correct"] for r, ok in zip(rows, keep) if ok), sum(keep)]
    result["all"] = [sum(col) for col in zip(*result.values())]
    return result


def show(counts):
    return " ".join(f"{g}={k}/{n} ({k/n:.8f})" if n else f"{g}=0/0 (undefined)" for g, (k, n) in counts.items())


def report(result, by_set, training=None, strict=False):
    raw = {g: [s["n_correct"], s["n"]] for g, s in result["scores"].items()}
    raw["all"] = [sum(col) for col in zip(*raw.values())]
    print("Unfiltered", show(raw))
    try:
        if training is None:
            training = training_fingerprints(os.environ.get("GENSHIFT_C_TRAIN"))
        if count(by_set, result["predictions"], set()) != raw:
            raise ValueError("replayed scores differ from the saved counters")
        official = count(by_set, result["predictions"], training)
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        if strict:
            raise
        print(f"Official score unavailable ({type(exc).__name__}): {str(exc).splitlines()[0] if str(exc) else 'input error'}")
        return
    result["official"] = {g: {"n_correct": k, "n": n, "acc": k / n if n else None} for g, (k, n) in official.items()}
    print("Official (no name-only matches with C training input)", show(official))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=os.environ.get("GENSHIFT_C_TRAIN"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    trained = training_fingerprints(args.train)
    for path in args.files or sorted((ROOT / "measurements").glob("*.json")):
        print(path.name)
        data = json.loads(path.read_text())
        groups = {g: shuffled(read_jsonl(eval_path(g, args.data_dir)))[:data["items"]["limit"]]
                  for g in data["items"]["sets"]}
        report(data, groups, trained, strict=True)
