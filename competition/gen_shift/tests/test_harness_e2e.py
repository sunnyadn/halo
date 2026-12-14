"""CPU end-to-end run of the harness: validate -> manifest -> build_sft -> eval (fake model with planted accuracies)
-> matrix, checking that matrix.py recovers the planted gap numbers and that the verdict flips at the line."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import matrix
import reference
from skills import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
TRAIN, HELD, SEEDS = ["A", "B", "C"], "H", [0, 1, 2]
IDX = {"A": 0, "B": 1, "C": 2}
BASE = {"A": 0.30, "B": 0.20, "C": 0.25, "H": 0.10}
N_EVAL = 100


def planted(i, s, j):
    if j == HELD:
        return BASE[j] + 0.15 + 0.05 * IDX[i] - 0.01 * s
    if j == i:
        return BASE[j] + 0.40 + 0.02 * s + 0.03 * IDX[i]
    return BASE[j] + 0.05 * IDX[j] + 0.01 * IDX[i]


def run(*args):
    proc = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    return proc.stdout


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pilot")
    styles = {"A": ("a", 0), "B": ("b", 0), "C": ("c", 0), "H": ("b", 7919)}
    gens = {}
    for name, (style, off) in styles.items():
        p = tmp / f"gen_{name}.py"
        p.write_text(f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport gen_example\n\n\n"
                     f"def generate(n, seed):\n    return gen_example.generate(n, seed + {off}, style={style!r})\n")
        gens[name] = p
    run("manifest.py", "--train", *[f"{g}={gens[g]}" for g in TRAIN], "--heldout", f"{HELD}={gens[HELD]}",
        "--out", tmp / "MANIFEST.json")
    reports = []
    for g in TRAIN + [HELD]:
        run("validate.py", "--gen", gens[g], "--name", g, "--n", N_EVAL, "--seed", 999, "--out", tmp / g / "eval")
        reports.append(tmp / g / "eval" / "report.json")
    eval_sets = [tmp / g / "eval" / "items.jsonl" for g in TRAIN + [HELD]]
    for g in TRAIN:
        for s in SEEDS:
            d = tmp / g / f"train_s{s}"
            run("validate.py", "--gen", gens[g], "--name", g, "--n", 140, "--seed", 1000 + s, "--out", d)
            reports.append(d / "report.json")
            run("build_sft.py", "--train", d / "items.jsonl", "--eval-sets", *eval_sets, "--n-train", 120,
                "--out", tmp / "sft" / f"{g}_s{s}.jsonl")
    items = [f"{g}={tmp / g / 'eval' / 'items.jsonl'}" for g in TRAIN + [HELD]]
    res = tmp / "results"
    run("eval.py", "--model", "base", "--items", *items, "--backend", "fake", "--limit", N_EVAL,
        "--fake-acc", ",".join(f"{j}={BASE[j]}" for j in BASE), "--out", res / "base.json")
    for i in TRAIN:
        for s in SEEDS:
            run("eval.py", "--model", f"{i}_s{s}", "--train-gen", i, "--seed", s, "--items", *items,
                "--backend", "fake", "--limit", N_EVAL,
                "--fake-acc", ",".join(f"{j}={planted(i, s, j)}" for j in BASE), "--out", res / f"{i}_s{s}.json")
    out = run("matrix.py", "--results", res, "--train-gens", *TRAIN, "--heldout", HELD,
              "--validate", *reports, "--manifest", tmp / "MANIFEST.json", "--out", tmp / "matrix.json")
    return tmp, json.loads((tmp / "matrix.json").read_text()), out


def test_validate_reports_clean_and_deterministic(pilot):
    tmp, _, _ = pilot
    rep = json.loads((tmp / "A" / "eval" / "report.json").read_text())
    assert rep["deterministic"] and rep["disagreement_rate"] == 0.0 and rep["n_clean"] == N_EVAL


def test_sft_rows_are_halo_chat_format_and_leak_free(pilot):
    tmp, _, _ = pilot
    eval_keys = {it["key"] for g in TRAIN + [HELD] for it in read_jsonl(tmp / g / "eval" / "items.jsonl")}
    for g in TRAIN:
        for s in SEEDS:
            rows = read_jsonl(tmp / "sft" / f"{g}_s{s}.jsonl")
            meta = json.loads((tmp / "sft" / f"{g}_s{s}.meta.json").read_text())
            assert len(rows) == 120 and not set(meta["keys"]) & eval_keys
            msgs = rows[0]["messages"]
            assert set(rows[0]) == {"messages"} and [m["role"] for m in msgs] == ["user", "assistant"]
            assert msgs[0]["content"].endswith(reference.FORMAT_INSTRUCTION)
            reference.normalize_answer(json.loads(msgs[1]["content"]))


def test_matrix_recovers_planted_numbers(pilot):
    _, res, out = pilot
    # hand-computed from planted(): G_s = 0.37 + 0.02 s; g_A = 0.345, g_B = 0.39, g_C = 0.435 (seed means)
    assert res["G"] == pytest.approx(0.39, abs=1e-9)
    assert res["G_se"] == pytest.approx(0.02 / 3 ** 0.5, abs=1e-9)
    for name, val in {"A": 0.345, "B": 0.39, "C": 0.435}.items():
        assert res["g_i"][name]["mean"] == pytest.approx(val, abs=1e-9)
    assert res["gain_mean"]["C"]["A"] == pytest.approx(0.02, abs=1e-9)  # row = trained on, col = tested on
    assert res["gain_mean"]["A"]["C"] == pytest.approx(0.10, abs=1e-9)
    assert res["signal_pass"] and "PASS" in out
    rk = res["ranking"]
    assert rk["same_seed_own_vs_H"]["winner_match_rate"] == 1.0
    assert rk["same_seed_own_vs_H"]["mean_tau_b"] == pytest.approx(1.0)
    # other-generator gain ranks A > B > C (0.075, 0.06, 0.045): opposite of H, so it picks the wrong winner
    assert rk["same_seed_other_vs_H"]["winner_match_rate"] == 0.0
    assert rk["same_seed_other_vs_H"]["mean_tau_b"] == pytest.approx(-1.0)
    assert res["validity"]["pooled_pilot_disagreement"] == 0.0 and not res["validity"]["confounded"]


def test_manifest_detects_changed_generator(pilot):
    tmp, _, _ = pilot
    gen = tmp / "gen_H.py"
    original = gen.read_text()
    gen.write_text(original + "\n# edited after freezing\n")
    try:
        errs = matrix.verify_manifest(tmp / "MANIFEST.json", [])
        assert errs and "H" in errs[0]
    finally:
        gen.write_text(original)


def _synthetic(own, other, noise):
    base = {g: 0.2 for g in TRAIN}
    acc = {(i, s): {j: base[j] + (own if j == i else other) + (noise[s] if j == i else 0) for j in TRAIN}
           for i in TRAIN for s in SEEDS}
    return matrix.compute(base, acc, TRAIN, None)


def test_verdict_flips_at_the_own_gain_line():
    # line = max(2 SE, 0.25 * mean own gain); with own = 0.40 and no noise the line is 0.10
    assert _synthetic(0.40, 0.29, [0, 0, 0])["signal_pass"]
    assert not _synthetic(0.40, 0.31, [0, 0, 0])["signal_pass"]


def test_verdict_flips_at_the_standard_error_line():
    quiet, noisy = _synthetic(0.40, 0.25, [0.0, 0.01, -0.01]), _synthetic(0.40, 0.25, [0.0, 0.3, -0.3])
    assert quiet["signal_pass"] and not noisy["signal_pass"]
    assert noisy["threshold"] == pytest.approx(2 * noisy["G_se"])


def test_validity_line():
    rep = lambda g, n, bad: {"gen": g, "n_returned": n, "deterministic": True, "counts": {"answer_mismatch": bad}}  # noqa: E731
    assert not matrix.validity([rep("A", 100, 20), rep("B", 100, 20), rep("H", 100, 90)], "H")["confounded"]
    assert matrix.validity([rep("A", 100, 21), rep("B", 100, 20)], "H")["confounded"]


def test_kendall_tau_b():
    assert matrix.kendall_tau_b([1, 2, 3], [10, 20, 30]) == 1.0
    assert matrix.kendall_tau_b([1, 2, 3], [30, 20, 10]) == -1.0
    assert matrix.kendall_tau_b([1, 2, 3], [20, 10, 30]) == pytest.approx(1 / 3)


def test_fewer_than_two_generators_refused():
    with pytest.raises(ValueError):
        matrix.compute({"A": 0.1}, {("A", 0): {"A": 0.5}, ("A", 1): {"A": 0.5}}, ["A"], None)


def test_validate_catches_wrong_answers_and_bad_prompts(tmp_path):
    gen = tmp_path / "gen_bad.py"
    gen.write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport gen_example\n\n\n"
        "def generate(n, seed):\n"
        "    items = gen_example.generate(n, seed, style='a')\n"
        "    for k, it in enumerate(items):\n"
        "        if k % 4 == 0 and it['answer']['start_utc']:\n"
        "            it['answer']['local_starts'][0] = it['answer']['local_starts'][0][:-6] + '+00:00'\n"
        "        if k % 4 == 1:\n"
        "            it['prompt'] += ' (that is UTC+3 for Ana)'\n"
        "    return items\n")
    run("validate.py", "--gen", gen, "--name", "bad", "--n", 80, "--seed", 5, "--out", tmp_path / "out")
    rep = json.loads((tmp_path / "out" / "report.json").read_text())
    assert rep["counts"]["bad_prompt"] == 20
    assert 15 <= rep["counts"]["answer_mismatch"] <= 20  # every 4th item, minus no-slot and real +00:00 ones
    assert rep["disagreement_rate"] == rep["counts"]["answer_mismatch"] / 80
