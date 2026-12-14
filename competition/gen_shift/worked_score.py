"""Replay full step-by-step answers on the four frozen test sets. No GPU needed."""
import gzip
import json
from pathlib import Path

from eval import score
from inputs_hf import eval_path
from skills import get_skill, read_jsonl, shuffled

HERE = Path(__file__).resolve().parent
SAVED = HERE / "measurements" / "worked"


def read(name, seed, items):
    with gzip.open(SAVED / f"worked_{name}_seed{seed}.json.gz", "rt") as f:
        data = json.load(f)
    skill = get_skill("tz_worked")
    cfg = data["decoding"]
    if (data["skill"], cfg["seed"], cfg["max_new_tokens"], cfg["greedy"], cfg["batch_size"]) != (skill.SKILL, seed, 2048, True, 128):
        raise ValueError("unexpected decoding settings")
    if bool(data["adapter"]) != (name == "B_s1"):
        raise ValueError("adapter mismatch")
    rows = data["predictions"]
    if len(rows) != 2000:
        raise ValueError("incomplete file")
    counts = []
    for i, (gen, group) in enumerate(items.items()):
        part = rows[500*i:500*(i+1)]
        if len(group) != 500 or [(r["test_gen"], r["key"]) for r in part] != [(gen, x["key"]) for x in group]:
            raise ValueError("test set mismatch")
        replies = {r["key"]: r["reply"] for r in part}
        _, checked = score(skill, group, lambda x: replies[x["key"]])
        if any(x["correct"] != y["correct"] for x, y in zip(checked, part)):
            raise ValueError("answer score mismatch")
        counts.append(sum(r["correct"] for r in checked))
    print(name, seed, "ABCH", counts, "total", sum(counts), "truncated", sum(r["truncated"] for r in rows))
    return rows


def rule_answer(problem):
    people = problem["participants"]
    if all(p["zone"] == "UTC" and p["start"] == "00:00" and p["end"] == "23:45"
           and len(p["days"]) == 7 for p in people):
        midnight = problem["date"] + "T00:00"
        return {"start_utc": midnight + "Z", "local_starts": [midnight + "+00:00"] * len(people)}
    return {"start_utc": None, "local_starts": None}


def main():
    items = {g: shuffled(read_jsonl(eval_path(g)))[:500] for g in "ABCH"}
    features = json.loads((HERE / "reanalysis/features.json").read_text())
    paths = sorted(SAVED.glob("worked_base_seed*.json.gz"))
    if not paths:
        raise ValueError("no saved runs")
    for file in paths:
        seed = int(file.name.split("_seed")[1].split(".")[0])
        base, model = [read(n, seed, items) for n in ("base", "B_s1")]
        pair = list(zip(base, model))
        outside = [x for g in "ACH" for x in items[g]]
        hits = sum(rule_answer(x["problem"]) == x["answer"] for x in outside)
        print("A+C+H combined", len(outside), "adapter",
              sum(x["correct"] for x in model if x["test_gen"] in ("A", "C", "H")), "rule", hits)
        print("net gain on base truncations", sum(b["correct"] - a["correct"] for a, b in pair if a["truncated"]))
        group = [(a, b) for a, b in pair if a["test_gen"] == "H" and not a["no_slot"]
                 and features["H"][a["key"]]["n_offsets"] >= 2]
        for subset in (group, [(a, b) for a, b in group if not a["truncated"]]):
            print("H multi-offset", len(subset), "base", sum(a["correct"] for a, b in subset),
                  "adapter", sum(b["correct"] for a, b in subset))


if __name__ == "__main__":
    main()
