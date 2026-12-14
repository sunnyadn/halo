"""Recompute historical scores and exploratory rank checks from item-level flags.

Run python competition/gen_shift/reanalysis/replay.py with Python 3.10+ and NumPy.
Each row of scores.csv is a public (generator, item key) from features.json.
Each 0/1 column is the exact-match verdict for one saved response. Within
each series the base and nine adapters answered the same 2,000 questions.
Direct and worked use vLLM. The transformers replay of the direct models
uses the same weights and different inference software. Never pool the two.
This calculation needs no GPU. It recomputes the arithmetic from saved scores.
The all-item comparison uses the SE across three training seeds. The
standardized comparison combines seed and item SEs in quadrature. Only
the standardized comparison was used for the six exploratory rank checks.
"""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = "ABCH"
MODELS = ["base"] + [f"{t}_s{i}" for t in "ABC" for i in range(3)]
SERIES = ["direct", "worked", "hf_direct"]


def load_scores(features):
    expected = {(t, k) for t in TESTS for k in features[t]}
    names = [f"{group}_{m}" for group in SERIES for m in MODELS]
    values = {}
    with (HERE / "scores.csv").open(newline="") as f:
        rows = csv.reader(f)
        if next(rows) != ["test_gen", "key", *names]:
            raise ValueError("Unexpected columns")
        for t, k, *flags in rows:
            if (t, k) in values or len(flags) != len(names) or set(flags) - {"0", "1"}:
                raise ValueError(f"Invalid or duplicate row for {t} {k}")
            values[t, k] = np.array(flags, dtype=int).reshape(3, 10)
    if values.keys() != expected or any(len(features[t]) != 500 for t in TESTS):
        raise ValueError("Expected all 500 item keys for each of A, B, C and H")
    return values


def strata(features):
    by = {t: {} for t in TESTS}
    for t in TESTS:
        for k, f in features[t].items():
            if f["no_slot"] or f["n_offsets"] < 2:
                continue
            b = ("2" if f["n_offsets"] == 2 else "3+", f["date_cross"])
            by[t].setdefault(b, []).append(k)
    keep = sorted((b for b in by["H"] if min(len(by[t].get(b, [])) for t in TESTS) >= 8), key=str)
    total = sum(len(by["H"][b]) for b in keep)
    for t in TESTS:
        for b in keep:
            yield TESTS.index(t), by[t][b], len(by["H"][b]) / total


def gap(x):
    """Axis 0 is the training source, axis 1 is the test source (H excluded)."""
    own = x[np.arange(3), np.arange(3)]
    return own - (x[:, :3].sum(axis=1) - own) / 2


def report(values, features, series, standardized=True):
    mode = "standardized" if standardized else "all 500 items per test set"
    print(f"\n{SERIES[series]}   ({mode}, gains in percentage points)")
    # Axes: training generator, test generator, training seed.
    gain = np.zeros((3, 4, 3))
    table = []
    groups = strata(features) if standardized else (
        (j, list(features[t]), 1.0) for j, t in enumerate(TESTS)
    )
    for j, keys, weight in groups:
        m = np.stack([values[TESTS[j], k][series] for k in keys], axis=1)
        delta = (m[1:] - m[0]).reshape(3, 3, -1)
        gain[:, j] += weight * delta.mean(axis=2)
        table.append((j, weight, delta.mean(axis=1)))

    own = gain[np.arange(3), np.arange(3)]
    others = (gain[:, :3].sum(axis=1) - own) / 2
    held = gain[:, 3]
    for label, x in [("Own", own), ("Other two", others), ("H", held),
                     ("Own minus other two", own - others), ("Own minus H", own - held)]:
        print(f"  {label:<22} {100*x.mean():+.4f}")
    seed_gaps = gap(gain)
    seed_se = seed_gaps.mean(axis=0).std(ddof=1) / np.sqrt(3)
    for i, name in enumerate("ABC"):
        row = " ".join(f"{t} {100*x:+.3f}" for t, x in zip(TESTS, gain[i].mean(axis=1)))
        print(f"  Trained on {name}    {row}    g_{name} {100*seed_gaps[i].mean():+.4f}")
    if not standardized:
        line = max(2 * seed_se, 0.25 * own.mean())
        print(f"  SE across training seeds {100*seed_se:.4f}    line {100*line:.4f}")
        return
    if SERIES[series] == "hf_direct":
        for t in TESTS:
            rows = [values[t, k][series] for k in features[t]]
            counts = np.stack(rows).sum(axis=0)
            print(f"  Original direct C_s1 on {t} (of 500)   base {counts[0]}   C_s1 {counts[MODELS.index('C_s1')]}")
        return

    # Resample item keys inside each test stratum. Keep predictions paired.
    rng = np.random.default_rng(0)
    draws = np.zeros((3, 4, 2000))
    for r in range(draws.shape[-1]):
        for j, weight, x in table:
            ix = rng.integers(0, x.shape[-1], x.shape[-1])
            draws[:, j, r] += weight * x[:, ix].mean(axis=1)
    item_se = gap(draws).mean(axis=0).std(ddof=1)
    total_se = np.hypot(seed_se, item_se)
    line = max(2 * total_se, 0.25 * own.mean())
    print(f"  SE across training seeds {100*seed_se:.4f}    item SE {100*item_se:.4f}"
          f"    combined SE {100*total_se:.4f}    line {100*line:.4f}")
    for i, j in combinations(range(3), 2):
        stable = []
        for x, y in [(own, draws[np.arange(3), np.arange(3)]), (held, draws[:, 3])]:
            diff = x[i] - x[j]
            se = np.hypot(diff.std(ddof=1) / np.sqrt(3), (y[i] - y[j]).std(ddof=1))
            stable.append(np.sign(diff.mean()) if abs(diff.mean()) > 2 * se else 0)
        print(f"  {TESTS[i]} vs {TESTS[j]} stable reversal (own vs H)   {bool(stable[0]*stable[1] < 0)}")


if __name__ == "__main__":
    features = json.loads((HERE / "features.json").read_text())
    scores = load_scores(features)
    for series in range(len(SERIES)):
        if SERIES[series] != "hf_direct":
            report(scores, features, series, standardized=False)
        report(scores, features, series)
