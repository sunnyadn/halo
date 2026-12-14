"""CPU checks for the paid-path code: eval.py's OpenAI backend against a stub server, and run_pilot.sh's CPU stages."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import reference
from skills import read_jsonl, user_message

ROOT = Path(__file__).resolve().parents[1]


def _wrapper(path, style, off=0):
    path.write_text(f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport gen_example\n\n\n"
                    f"def generate(n, seed):\n    return gen_example.generate(n, seed + {off}, style={style!r})\n")


def test_openai_backend_against_stub_server(tmp_path):
    _wrapper(tmp_path / "gen.py", "a")
    subprocess.run([sys.executable, "validate.py", "--gen", tmp_path / "gen.py", "--name", "A", "--n", "20",
                    "--seed", "3", "--out", tmp_path / "A"], cwd=ROOT, check=True, capture_output=True)
    items = read_jsonl(tmp_path / "A" / "items.jsonl")
    # correct JSON (wrapped in chatter) for even items, nothing parseable for odd ones
    replies = {user_message(reference, it["prompt"]): (f"Here you go:\n{reference.answer_json(it['answer'])}"
                                                       if k % 2 == 0 else "I cannot tell.")
               for k, it in enumerate(items)}
    seen = []

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            out = json.dumps({"choices": [{"message": {"role": "assistant",
                                                       "content": replies[body["messages"][0]["content"]]}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        subprocess.run([sys.executable, "eval.py", "--model", "A_s0", "--train-gen", "A", "--seed", "0",
                        "--items", f"A={tmp_path / 'A' / 'items.jsonl'}", "--limit", "20",
                        "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--max-tokens", "333",
                        "--concurrency", "4", "--out", tmp_path / "res.json"], cwd=ROOT, check=True,
                       capture_output=True)
    finally:
        server.shutdown()
    res = json.loads((tmp_path / "res.json").read_text())
    main_scores = {k: res["scores"]["A"][k] for k in ("n", "acc", "primary_field_acc", "parse_rate")}
    assert main_scores == {"n": 20, "acc": 0.5, "primary_field_acc": 0.5, "parse_rate": 0.5}
    assert res["scores"]["A"]["always_no_slot_floor"] == res["scores"]["A"]["n_no_slot"] / 20
    assert len(seen) == 20
    path, body = seen[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "A_s0" and body["temperature"] == 0.0 and body["max_tokens"] == 333
    assert body["messages"][0]["role"] == "user" and len(body["messages"]) == 1


def test_runbook_cpu_stages(tmp_path):
    gens = tmp_path / "generators"
    gens.mkdir()
    for name, style, off in [("A", "a", 0), ("B", "b", 0), ("C", "c", 0), ("H", "b", 7919)]:
        _wrapper(gens / f"{name}.py", style, off)
    env = {**os.environ, "WORK": str(tmp_path), "N_EVAL": "30", "N_TRAIN": "40"}
    env.pop("VIRTUAL_ENV", None)
    run = lambda *a: subprocess.run(["bash", "run_pilot.sh", *a], cwd=ROOT, env=env, capture_output=True, text=True)  # noqa: E731
    p = run("data")
    assert p.returncode == 0, p.stderr[-3000:]
    for g in "ABC":
        for s in range(3):
            assert len(read_jsonl(tmp_path / "data" / "sft" / f"{g}_s{s}.jsonl")) == 40
    items = [f"{g}={tmp_path / 'data' / g / 'eval' / 'items.jsonl'}" for g in "ABCH"]
    ev = [sys.executable, "eval.py", "--backend", "fake", "--limit", "30", "--items", *items]
    subprocess.run([*ev, "--model", "base", "--fake-acc", "A=0.3,B=0.3,C=0.3,H=0.3",
                    "--out", tmp_path / "results" / "base.json"], cwd=ROOT, check=True, capture_output=True)
    for g in "ABC":
        for s in range(3):
            acc = ",".join(f"{j}={0.8 if j == g else 0.4}" for j in "ABCH")
            subprocess.run([*ev, "--model", f"{g}_s{s}", "--train-gen", g, "--seed", str(s), "--fake-acc", acc,
                            "--out", tmp_path / "results" / f"{g}_s{s}.json"], cwd=ROOT, check=True, capture_output=True)
    p = run("matrix")
    assert p.returncode == 0, p.stderr[-3000:]
    assert "Signal: G = +0.4000" in p.stdout and "PASS" in p.stdout
    manifest = json.loads((gens / "MANIFEST.json").read_text())
    assert manifest["heldout"]["H"]["file"] == "H.py"  # relative, so it verifies on another machine
