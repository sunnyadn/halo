"""Outcome-blind item features for the evaluated items (Addendum 5). Reads only data/*/eval/items.jsonl; the 500
scored items per set are the first 500 in the evaluation's fixed order (skills.shuffled). Never reads correctness.

The frozen reanalysis/features.json used for the reported tables is kept as is. Rerunning this script writes
reanalysis/features_recomputed.json. With tzdata 2026f, 4 Havana items get different features; one of them changes
a stratum (A's selected items 421 -> 422), and the gaps become +6.07 / +29.95 / +13.18 points instead of
+6.08 / +29.95 / +13.22, with 0 of 6 stable rank reversals either way."""
import json, sys, collections
from datetime import date
from zoneinfo import ZoneInfo
sys.path.insert(0, ".")
import reference as R
import skills

ALLDAYS = {"Mon", "Tue", "Wed", "Thu", "Fri"}

def feats(item):
    p = item["problem"]; a = item["answer"]
    parts = p["participants"]
    zones = {q["zone"] for q in parts}
    win = R.organizer_window(p)
    mid = (win[0][0] + win[-1][1]) // 2
    offs = {R._offset_min(ZoneInfo(q["zone"]), mid) for q in parts}
    overnight = any(R._minutes(q["end"]) <= R._minutes(q["start"]) for q in parts)
    nonstd_days = any(set(q["days"]) != ALLDAYS for q in parts)
    date_cross = False
    if a["start_utc"] is not None:
        d0 = a["local_starts"][0][:10]
        date_cross = any(s[:10] != d0 for s in a["local_starts"])
    return {
        "no_slot": a["start_utc"] is None,
        "n_part": len(parts),
        "n_zones": len(zones),
        "n_offsets": len(offs),
        "single_offset": len(offs) == 1,
        "offset_change_near": R.touches_offset_change(p),
        "overnight": overnight,
        "nonstd_days": nonstd_days,
        "date_cross": date_cross,
        "duration": p["duration_min"],
    }

def evaluated_keys(test):
    return [it["key"] for it in skills.shuffled(skills.read_jsonl(f"data/{test}/eval/items.jsonl"))[:500]]

def load():
    out = {}
    for t in "ABCH":
        items = {json.loads(l)["key"]: json.loads(l) for l in open(f"data/{t}/eval/items.jsonl")}
        ks = evaluated_keys(t)
        assert len(ks) == 500 and len(set(ks)) == 500, (t, len(ks))
        out[t] = {k: feats(items[k]) for k in ks}
    return out

if __name__ == "__main__":
    F = load()
    json.dump(F, open("reanalysis/features_recomputed.json", "w"))
    for name in ["no_slot", "n_part", "n_zones", "n_offsets", "single_offset", "offset_change_near", "overnight",
                 "nonstd_days", "date_cross", "duration"]:
        print(f"== {name}")
        for t in "ABCH":
            c = collections.Counter(f[name] for f in F[t].values())
            print(f"  {t}: " + ", ".join(f"{k}:{v}" for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))))
    print("== solvable & n_offsets>1 count")
    for t in "ABCH":
        print(" ", t, sum(1 for f in F[t].values() if not f["no_slot"] and f["n_offsets"] > 1))
