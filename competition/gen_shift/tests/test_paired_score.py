import http.client
import json
from pathlib import Path
from urllib.error import URLError

import pytest

import paired_score as ps


def question(key, names, duration=30):
    return {"key": key, "problem": {"date": "2026-12-12", "duration_min": duration,
            "participants": [{"name": n, "zone": "UTC"} for n in names]}}


def test_name_only():
    a = question("a", ["A", "B"])
    b = question("b", ["C", "D"])
    assert ps.fingerprint(a) == ps.fingerprint(b)
    assert ps.fingerprint(a) != ps.fingerprint(question("c", ["C", "D"], 45))
    a["problem"]["participants"][0]["zone"] = "Europe/Paris"
    assert ps.fingerprint(a) != ps.fingerprint(b)


@pytest.mark.parametrize("failure", [URLError("offline"), ValueError("checksum mismatch"), http.client.IncompleteRead(b"partial", 137)])
def test_original_score_survives(failure, monkeypatch, capsys, tmp_path):
    def unavailable(_):
        raise failure
    monkeypatch.setattr(ps, "training_fingerprints", unavailable)
    d = {"scores": {"C": {"n": 2, "n_correct": 1}}}
    ps.report(d, {})
    out = capsys.readouterr().out
    assert "all=1/2" in out and "Official score unavailable" in out
    assert "official" not in d
    (tmp_path / "raw.json").write_text(json.dumps(d))
    assert json.loads((tmp_path / "raw.json").read_text()) == d
    with pytest.raises(type(failure)):
        ps.report(d, {}, strict=True)


def test_bad_checksum(tmp_path):
    p = tmp_path / "train"
    p.write_text("[]")
    with pytest.raises(ValueError, match="input checksum mismatch"):
        ps.training_fingerprints(p)


@pytest.mark.parametrize("model, correct", [("base", 273), ("C_s1_retrain", 549)])
def test_saved_rows(model, correct):
    d = json.loads((Path(ps.ROOT) / "measurements" / (model + ".json")).read_text())
    groups = {g: ps.shuffled(ps.read_jsonl(ps.eval_path(g)))[:500] for g in "ABCH"}
    ps.report(d, groups, set(), strict=True)
    assert d["official"]["all"]["n_correct"] == correct
    masked = {ps.fingerprint(groups["C"][0])}
    ps.report(d, groups, masked, strict=True)
    assert d["official"]["all"]["n"] < 2000
    assert len(d["predictions"]) == 2000
    with pytest.raises(ValueError, match="duplicate"):
        ps.count(groups, d["predictions"][:-1], set())


def test_bad_cache(tmp_path):
    path = tmp_path / "A/eval/items.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad cache")
    with pytest.raises(ValueError, match="input checksum mismatch"):
        ps.eval_path("A", tmp_path)


def test_bad_download(tmp_path, monkeypatch):
    import io
    import inputs_hf
    monkeypatch.setattr(inputs_hf.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"short"))
    with pytest.raises(ValueError, match="input checksum mismatch"):
        ps.eval_path("A", tmp_path)
    assert not (tmp_path / "A/eval/items.jsonl").exists()
