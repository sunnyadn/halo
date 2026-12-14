"""Addendum 5 Part 1: item-type-standardized reanalysis of the frozen pilot records.

Usage: python3 reanalysis/stratified.py [results_dir] [out_prefix]
Reads reanalysis/features.json (outcome-blind, from features.py) and <results_dir>/*.raw.jsonl.
G is computed with matrix.compute on standardized accuracies (same formulas as the pre-registered G).
"""
import json, sys, statistics, collections
import numpy as np
sys.path.insert(0, ".")
import matrix

RES = sys.argv[1] if len(sys.argv) > 1 else "results_arc/results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "reanalysis/out"
TESTS = ["A", "B", "C", "H"]
TRAIN = ["A", "B", "C"]
SEEDS = [0, 1, 2]
NBOOT = 2000

F = json.load(open("reanalysis/features.json"))


def load_correct():
    """corr[model][test][key] = bool. model = 'base' or (gen, seed)."""
    corr = {}
    names = [("base", "base")] + [((g, s), f"{g}_s{s}") for g in TRAIN for s in SEEDS]
    for m, fn in names:
        d = collections.defaultdict(dict)
        for line in open(f"{RES}/{fn}.raw.jsonl"):
            r = json.loads(line)
            d[r["test_gen"]][r["key"]] = bool(r["correct"])
        for t in TESTS:
            assert set(d[t]) == set(F[t]), (fn, t)
        corr[m] = d
    return corr


def s_primary(f):
    return (("2" if f["n_offsets"] == 2 else "3+"), f["date_cross"])


def s_fine(f):
    return (min(f["n_offsets"], 4), f["date_cross"], f["offset_change_near"])


def eligible(f):
    return (not f["no_slot"]) and f["n_offsets"] >= 2


def build(stratum_fn, min_n, weights):
    """Returns strata kept, per-test item keys per stratum, weights, coverage table."""
    keys = {t: collections.defaultdict(list) for t in TESTS}
    for t in TESTS:
        for k, f in F[t].items():
            if eligible(f):
                keys[t][stratum_fn(f)].append(k)
    allstrata = sorted(set().union(*[set(keys[t]) for t in TESTS]), key=str)
    kept = [s for s in allstrata if all(len(keys[t][s]) >= min_n for t in TESTS)]
    dropped = [s for s in allstrata if s not in kept]
    if weights == "H":
        raw = {s: len(keys["H"][s]) for s in kept}
    else:  # pooled
        raw = {s: sum(len(keys[t][s]) for t in TESTS) for s in kept}
    tot = sum(raw.values())
    w = {s: raw[s] / tot for s in kept}
    cov = {
        "strata": [{"stratum": str(s), **{t: len(keys[t][s]) for t in TESTS}, "w": w[s]} for s in kept],
        "dropped": [{"stratum": str(s), **{t: len(keys[t][s]) for t in TESTS}} for s in dropped],
        "kept_items": {t: sum(len(keys[t][s]) for s in kept) for t in TESTS},
        "eligible_items": {t: sum(len(v) for v in keys[t].values()) for t in TESTS},
        "ess": {t: 1.0 / sum(w[s] ** 2 / len(keys[t][s]) for s in kept) for t in TESTS},
    }
    return kept, {t: {s: keys[t][s] for s in kept} for t in TESTS}, w, cov


def std_acc(corr, kept, keys, w, idx=None):
    """acc_std[model][test]. idx: optional bootstrap index arrays idx[t][s] into keys[t][s]."""
    out = {}
    for m, d in corr.items():
        out[m] = {}
        for t in TESTS:
            a = 0.0
            for s in kept:
                ks = keys[t][s]
                v = np.fromiter((d[t][k] for k in ks), dtype=float, count=len(ks))
                if idx is not None:
                    v = v[idx[t][s]]
                a += w[s] * v.mean()
            out[m][t] = a
    return out


def unweighted_acc(corr, kept, keys):
    out = {}
    for m, d in corr.items():
        out[m] = {}
        for t in TESTS:
            ks = [k for s in kept for k in keys[t][s]]
            out[m][t] = sum(d[t][k] for k in ks) / len(ks)
    return out


def run_compute(acc, train):
    base = {t: acc["base"][t] for t in TESTS}
    tr = {(g, s): acc[(g, s)] for g in train for s in SEEDS}
    return matrix.compute(base, tr, train, "H")


def views(acc, train):
    """(e) column view and (f) H-referenced gap, seed means."""
    col = {}
    for j in train:
        own = statistics.mean(acc[(j, s)][j] for s in SEEDS)
        oth = statistics.mean(acc[(i, s)][j] for i in train if i != j for s in SEEDS)
        col[j] = own - oth
    gain = lambda i, j: statistics.mean(acc[(i, s)][j] for s in SEEDS) - acc["base"][j]  # noqa: E731
    href = {i: gain(i, i) - gain(i, "H") for i in train}
    return {"column_view": col, "column_mean": statistics.mean(col.values()), "H_ref_gap": href,
            "gain_on_H": {i: gain(i, "H") for i in train}, "own_gain": {i: gain(i, i) for i in train}}


def precomp(corr, kept, keys):
    """Per (model, test, stratum) correctness arrays for fast bootstrap."""
    return {m: {t: {s: np.fromiter((d[t][k] for k in keys[t][s]), dtype=float) for s in kept} for t in TESTS}
            for m, d in corr.items()}


def boot_G(P, kept, keys, w, train, rng):
    Gs = []
    models = list(P)
    for _ in range(NBOOT):
        idx = {t: {s: rng.integers(0, len(keys[t][s]), len(keys[t][s])) for s in kept} for t in TESTS}
        acc = {m: {t: sum(w[s] * P[m][t][s][idx[t][s]].mean() for s in kept) for t in TESTS} for m in models}
        base = acc["base"]
        # seed-averaged G
        g = []
        for i in train:
            own = statistics.mean(acc[(i, s)][i] for s in SEEDS) - base[i]
            oth = statistics.mean(statistics.mean(acc[(i, s)][j] for s in SEEDS) - base[j] for j in train if j != i)
            g.append(own - oth)
        Gs.append(statistics.mean(g))
    return float(np.std(Gs, ddof=1))


def analysis(corr, stratum_fn, min_n, weights, train, rng, do_boot=True):
    kept, keys, w, cov = build(stratum_fn, min_n, weights)
    acc = std_acc(corr, kept, keys, w)
    res = run_compute(acc, train)
    se_item = boot_G(precomp(corr, kept, keys), kept, keys, w, train, rng) if do_boot else None
    se_seed = res["G_se"]
    out = {"coverage": cov, "acc_std": {str(m): v for m, v in acc.items()}, "compute": res, "views": views(acc, train)}
    if do_boot:
        se_tot = (se_seed ** 2 + se_item ** 2) ** 0.5
        line = max(2 * se_tot, 0.25 * res["mean_own_gain"])
        out["decision"] = {"G_std": res["G"], "SE_seed": se_seed, "SE_item": se_item, "SE_total": se_tot,
                           "mean_own_gain_std": res["mean_own_gain"], "line": line, "persists": res["G"] >= line}
    return out, (kept, keys, w)


def main():
    corr = load_correct()
    rng = np.random.default_rng(0)
    R = {}
    R["primary"], (kept, keys, w) = analysis(corr, s_primary, 8, "H", TRAIN, rng)
    # (a) same subset, unweighted
    ua = unweighted_acc(corr, kept, keys)
    R["a_unweighted_subset"] = {"compute": run_compute(ua, TRAIN), "views": views(ua, TRAIN)}
    # (b) A+B only, same standardization
    R["b_AB_only"], _ = analysis(corr, s_primary, 8, "H", ["A", "B"], np.random.default_rng(0))
    # (c) finer strata
    R["c_fine"], _ = analysis(corr, s_fine, 5, "H", TRAIN, np.random.default_rng(0))
    # (d) pooled weights
    R["d_pooled"], _ = analysis(corr, s_primary, 8, "pooled", TRAIN, np.random.default_rng(0))
    verdicts = {k: R[k]["decision"]["persists"] for k in ["primary", "c_fine", "d_pooled"]}
    R["fragile"] = any(v != verdicts["primary"] for v in verdicts.values())
    R["verdicts"] = verdicts
    json.dump(R, open(OUT + ".json", "w"), indent=1, default=str)
    report(R)


def fmt(x):
    return f"{x:+.4f}"


def report(R):
    L = []
    p = R["primary"]
    L.append("## Coverage (primary: solvable, >=2 offsets; strata n_offsets {2,3+} x date_cross; weights = H)")
    L.append("| stratum | A | B | C | H | weight |")
    L.append("|---|---|---|---|---|---|")
    for r in p["coverage"]["strata"]:
        L.append(f"| {r['stratum']} | {r['A']} | {r['B']} | {r['C']} | {r['H']} | {r['w']:.3f} |")
    for r in p["coverage"]["dropped"]:
        L.append(f"| {r['stratum']} (not comparable) | {r['A']} | {r['B']} | {r['C']} | {r['H']} | - |")
    c = p["coverage"]
    L.append("kept / eligible items: " + ", ".join(f"{t} {c['kept_items'][t]}/{c['eligible_items'][t]}" for t in TESTS))
    L.append("effective n after weighting: " + ", ".join(f"{t} {c['ess'][t]:.0f}" for t in TESTS))
    L.append("")
    for name in ["primary", "c_fine", "d_pooled", "b_AB_only"]:
        r = R[name]; d = r["decision"]; cm = r["compute"]
        L.append(f"## {name}")
        if name == "c_fine":
            c = r["coverage"]
            L.append(f"strata kept {len(c['strata'])}, dropped {len(c['dropped'])}; kept items " +
                     ", ".join(f"{t} {c['kept_items'][t]}" for t in TESTS) + "; ESS " +
                     ", ".join(f"{t} {c['ess'][t]:.0f}" for t in TESTS))
        L.append(f"G_std {fmt(d['G_std'])}  SE_seed {d['SE_seed']:.4f}  SE_item {d['SE_item']:.4f}  "
                 f"SE_total {d['SE_total']:.4f}  mean own gain {d['mean_own_gain_std']:+.4f}  line {d['line']:.4f}  "
                 f"-> {'PERSISTS' if d['persists'] else 'BELOW LINE'}")
        L.append("G by seed: " + ", ".join(f"s{s} {fmt(v)}" for s, v in cm["G_by_seed"].items()))
        L.append("g_i: " + ", ".join(f"{i} {fmt(v['mean'])} (seed SE {v['se']:.4f})" for i, v in cm["g_i"].items()))
        L.append("gain_std(i,j) seed means:")
        for i, row in cm["gain_mean"].items():
            L.append(f"  {i}: " + "  ".join(f"{j} {fmt(v)}" for j, v in row.items()))
        L.append("base acc_std: " + "  ".join(f"{j} {v:.4f}" for j, v in cm["acc_base"].items()))
        v = r["views"]
        L.append("(e) column view: " + ", ".join(f"{j} {fmt(x)}" for j, x in v["column_view"].items()) +
                 f"; mean {fmt(v['column_mean'])}")
        L.append("(f) H-referenced gap: " + ", ".join(f"{i} {fmt(x)}" for i, x in v["H_ref_gap"].items()))
        rk = cm.get("ranking", {})
        if rk:
            L.append("ranking: seed-mean own vs H " + json.dumps(rk.get("seed_mean_own_vs_H"), default=str) +
                     "; same-seed own vs H " + json.dumps(rk.get("same_seed_own_vs_H"), default=str))
        L.append("")
    a = R["a_unweighted_subset"]["compute"]
    L.append("## (a) same subset, unweighted")
    L.append(f"G {fmt(a['G'])} (seed SE {a['G_se']:.4f}); g_i " +
             ", ".join(f"{i} {fmt(v['mean'])}" for i, v in a["g_i"].items()))
    L.append("(f) H-referenced gap: " + ", ".join(f"{i} {fmt(x)}" for i, x in R["a_unweighted_subset"]["views"]["H_ref_gap"].items()))
    L.append("")
    L.append(f"verdicts: {R['verdicts']}  fragile: {R['fragile']}")
    open(OUT + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
