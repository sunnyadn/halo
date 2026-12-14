"""Transfer matrix, G with its seed standard error, the plan.md kill-line verdict, per-model gaps g_i and the
held-out-generator ranking check (plan.md addendum). Reads eval.py result JSONs and validate.py reports."""

import argparse
import glob
import hashlib
import itertools
import json
import statistics
from pathlib import Path

from skills import write_json

VALIDITY_MAX_DISAGREEMENT = 0.20
SIGNAL_SE_MULT = 2.0
SIGNAL_OWN_GAIN_FRAC = 0.25


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    conc = disc = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        dx, dy = x[i] - x[j], y[i] - y[j]
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            tx += 1
        elif dy == 0:
            ty += 1
        elif (dx > 0) == (dy > 0):
            conc += 1
        else:
            disc += 1
    denom = ((conc + disc + tx) * (conc + disc + ty)) ** 0.5
    return (conc - disc) / denom if denom else None


def _winners(scores: dict[str, float]) -> set[str]:
    best = max(scores.values())
    return {k for k, v in scores.items() if v == best}


def _agree(a: dict[str, float], b: dict[str, float]) -> dict:
    names = sorted(a)
    wa, wb = _winners(a), _winners(b)
    return {"winner_match": wa == wb, "winners": [sorted(wa), sorted(wb)],
            "kendall_tau_b": kendall_tau_b([a[n] for n in names], [b[n] for n in names])}


def _summ(pairs: list[dict]) -> dict:
    taus = [p["kendall_tau_b"] for p in pairs if p["kendall_tau_b"] is not None]
    return {"n_pairs": len(pairs), "winner_match_rate": sum(p["winner_match"] for p in pairs) / len(pairs),
            "mean_tau_b": statistics.mean(taus) if taus else None, "pairs": pairs}


def compute(acc_base: dict[str, float], acc: dict[tuple[str, int], dict[str, float]], train_gens: list[str],
            heldout: str | None) -> dict:
    """acc_base[test_gen]; acc[(train_gen, seed)][test_gen]. Returns every number the report prints."""
    if len(train_gens) < 2:
        raise ValueError("need at least 2 training generators (the off-diagonal mean is empty otherwise)")
    seeds = sorted({s for (_, s) in acc})
    missing = [(i, s) for i in train_gens for s in seeds if (i, s) not in acc]
    if missing:
        raise ValueError(f"missing trained-model results for {missing}")
    if len(seeds) < 2:
        raise ValueError("need at least 2 seeds for a standard error")

    def gain(i, j, s):
        return acc[(i, s)][j] - acc_base[j]

    g = {s: {i: gain(i, i, s) - statistics.mean(gain(i, j, s) for j in train_gens if j != i) for i in train_gens}
         for s in seeds}
    G_s = {s: statistics.mean(g[s].values()) for s in seeds}
    G = statistics.mean(G_s.values())
    se = statistics.stdev(G_s.values()) / len(seeds) ** 0.5
    mean_own = statistics.mean(gain(i, i, s) for i in train_gens for s in seeds)
    threshold = max(SIGNAL_SE_MULT * se, SIGNAL_OWN_GAIN_FRAC * mean_own)
    out = {
        "seeds": seeds, "train_gens": train_gens, "heldout": heldout,
        "acc_base": acc_base,
        "gain_mean": {i: {j: statistics.mean(gain(i, j, s) for s in seeds) for j in acc_base} for i in train_gens},
        "gain_by_seed": {str(s): {i: {j: gain(i, j, s) for j in acc_base} for i in train_gens} for s in seeds},
        "g_i": {i: {"mean": statistics.mean(g[s][i] for s in seeds),
                    "se": statistics.stdev(g[s][i] for s in seeds) / len(seeds) ** 0.5,
                    "by_seed": {str(s): g[s][i] for s in seeds}} for i in train_gens},
        "G_by_seed": {str(s): v for s, v in G_s.items()}, "G": G, "G_se": se,
        "mean_own_gain": mean_own, "threshold": threshold, "signal_pass": G >= threshold,
    }
    if heldout is not None:
        own = {s: {i: gain(i, i, s) for i in train_gens} for s in seeds}
        other = {s: {i: statistics.mean(gain(i, j, s) for j in train_gens if j != i) for i in train_gens} for s in seeds}
        on_h = {s: {i: gain(i, heldout, s) for i in train_gens} for s in seeds}
        mean_over = lambda d: {i: statistics.mean(d[s][i] for s in seeds) for i in train_gens}  # noqa: E731
        cross = [(a, b) for a in seeds for b in seeds if a != b]
        out["ranking"] = {
            "same_seed_own_vs_H": _summ([_agree(own[s], on_h[s]) for s in seeds]),
            "same_seed_other_vs_H": _summ([_agree(other[s], on_h[s]) for s in seeds]),
            "cross_seed_own_vs_H": _summ([_agree(own[a], on_h[b]) for a, b in cross]),
            "cross_seed_other_vs_H": _summ([_agree(other[a], on_h[b]) for a, b in cross]),
            "noise_ceiling_H_vs_H": _summ([_agree(on_h[a], on_h[b]) for a, b in cross if a < b]),
            "seed_mean_own_vs_H": _agree(mean_over(own), mean_over(on_h)),
            "seed_mean_other_vs_H": _agree(mean_over(other), mean_over(on_h)),
            "gain_on_H_mean": mean_over(on_h),
        }
    return out


def validity(reports: list[dict], heldout: str | None) -> dict:
    def unconfirmed(r):
        c = r["counts"]
        return sum(c.get(k, 0) for k in ("bad_item_shape", "bad_problem", "bad_answer_format", "answer_mismatch"))

    per = {}
    for r in reports:
        p = per.setdefault(r["gen"], {"n": 0, "unconfirmed": 0, "deterministic": True})
        p["n"] += r["n_returned"]
        p["unconfirmed"] += unconfirmed(r)
        p["deterministic"] &= r["deterministic"]
    for p in per.values():
        p["disagreement_rate"] = p["unconfirmed"] / p["n"] if p["n"] else 1.0
    pilot = [g for g in per if g != heldout]
    n = sum(per[g]["n"] for g in pilot)
    pooled = sum(per[g]["unconfirmed"] for g in pilot) / n if n else None
    return {"per_gen": per, "pooled_pilot_disagreement": pooled,
            "confounded": pooled is not None and pooled > VALIDITY_MAX_DISAGREEMENT}


def verify_manifest(manifest_path: str, reports: list[dict]) -> list[str]:
    m = json.loads(Path(manifest_path).read_text())
    errs = []
    entries = {**m["train"], **m["heldout"]}
    for name, e in entries.items():
        f = Path(manifest_path).resolve().parent / e["file"]
        if not f.exists():
            errs.append(f"{name}: {f} not found")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != e["sha256"]:
            errs.append(f"{name}: generator file changed since the manifest was written")
    for r in reports:
        if r["gen"] in entries and r["gen_sha256"] != entries[r["gen"]]["sha256"]:
            errs.append(f"{r['gen']} seed {r['seed']}: items came from a generator other than the frozen one")
    return errs


def load_results(results_dir: str):
    base, acc = None, {}
    for path in sorted(glob.glob(str(Path(results_dir) / "*.json"))):
        r = json.loads(Path(path).read_text())
        if "scores" not in r:
            continue
        scores = {g: v["acc"] for g, v in r["scores"].items()}
        if r["train_gen"] is None:
            if base is not None:
                raise SystemExit(f"two base-model results ({path})")
            base = scores
        else:
            key = (r["train_gen"], r["seed"])
            if key in acc:
                raise SystemExit(f"duplicate result for {key} ({path})")
            acc[key] = scores
    if base is None:
        raise SystemExit("no base-model result (eval.py without --train-gen)")
    return base, acc


def verdict_lines(res: dict, val: dict | None) -> list[str]:
    lines = []
    if val is not None:
        rate = val["pooled_pilot_disagreement"]
        lines.append(f"Validity: pooled disagreement {rate:.3f} vs line {VALIDITY_MAX_DISAGREEMENT:.2f} -> "
                     + ("CONFOUNDED: after one spec clarification, switch to skill 2 (drop if skill 2 also fails)."
                        if val["confounded"] else "ok."))
    lines.append(f"Signal: G = {res['G']:+.4f} (SE {res['G_se']:.4f} over {len(res['seeds'])} seeds); line = max("
                 f"{SIGNAL_SE_MULT:g} x SE = {SIGNAL_SE_MULT * res['G_se']:.4f}, {SIGNAL_OWN_GAIN_FRAC:g} x mean gain(i,i) "
                 f"= {SIGNAL_OWN_GAIN_FRAC * res['mean_own_gain']:.4f}) = {res['threshold']:.4f} -> "
                 + ("PASS: continue to the full version." if res["signal_pass"] else
                    "MISS: no stable average gap detected; run the same pilot on skill 2 (drop if it also misses)."))
    if res["mean_own_gain"] <= 0:
        lines.append("Note: mean gain(i,i) <= 0, so SFT did not help even in-distribution; G is uninformative.")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="directory of eval.py result JSONs")
    ap.add_argument("--train-gens", nargs="+", required=True)
    ap.add_argument("--heldout", default=None, help="held-out generator name (scored, never trained on)")
    ap.add_argument("--validate", nargs="*", default=[], help="validate.py report.json files")
    ap.add_argument("--manifest", default=None, help="manifest.py output; checked against files and reports")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    reports = [json.loads(Path(p).read_text()) for p in args.validate]
    if args.manifest:
        errs = verify_manifest(args.manifest, reports)
        if errs:
            raise SystemExit("manifest check failed:\n  " + "\n  ".join(errs))
    base, acc = load_results(args.results)
    tests = list(args.train_gens) + ([args.heldout] if args.heldout else [])
    absent = [t for t in tests if t not in base or any(t not in v for v in acc.values())]
    if absent:
        raise SystemExit(f"eval sets missing from some results: {absent}")
    acc = {k: {t: v[t] for t in tests} for k, v in acc.items() if k[0] in args.train_gens}
    res = compute({t: base[t] for t in tests}, acc, args.train_gens, args.heldout)
    val = validity(reports, args.heldout) if reports else None
    res["validity"] = val

    cols = tests
    print("gain(i,j), mean over seeds (rows: trained on i; cols: tested on j)")
    print("train\\test " + " ".join(f"{c:>9}" for c in cols) + "      g_i (SE)")
    for i in args.train_gens:
        gi = res["g_i"][i]
        print(f"{i:>10} " + " ".join(f"{res['gain_mean'][i][c]:+9.3f}" for c in cols)
              + f"   {gi['mean']:+.3f} ({gi['se']:.3f})")
    print(f"{'base acc':>10} " + " ".join(f"{base[c]:9.3f}" for c in cols))
    if "ranking" in res:
        rk = res["ranking"]
        print(f"Ranking vs held-out {args.heldout}: same-seed own-gain winner matches H winner in "
              f"{rk['same_seed_own_vs_H']['winner_match_rate']:.2f} of seeds (mean tau_b "
              f"{rk['same_seed_own_vs_H']['mean_tau_b']}); other-gen gain: "
              f"{rk['same_seed_other_vs_H']['winner_match_rate']:.2f} (tau_b {rk['same_seed_other_vs_H']['mean_tau_b']}); "
              f"H-vs-H across seeds (noise ceiling): {rk['noise_ceiling_H_vs_H']['winner_match_rate']:.2f} "
              f"(tau_b {rk['noise_ceiling_H_vs_H']['mean_tau_b']}).")
    for line in verdict_lines(res, val):
        print(line)
    if args.out:
        write_json(args.out, res)


if __name__ == "__main__":
    main()
