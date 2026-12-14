"""Freeze the generator roster before any training: sha256 of each training generator and of the held-out one (H).
matrix.py refuses to run if a file's hash no longer matches. Commit the manifest (or post its hash) before training."""

import argparse
import datetime
import hashlib
import os
from pathlib import Path

from skills import write_json


def _pair(s):
    name, _, path = s.partition("=")
    if not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {s!r}")
    return name, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", type=_pair, required=True, help="NAME=generator.py for each training arm")
    ap.add_argument("--heldout", type=_pair, required=True, help="NAME=generator.py, never trained on")
    ap.add_argument("--data", default=None, help="data dir with <gen>/<set>/report.json+items.jsonl (Addendum 3 gate)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = [n for n, _ in args.train] + [args.heldout[0]]
    if len(set(names)) != len(names):
        raise SystemExit("generator names must be distinct")

    root = Path(args.out).resolve().parent

    def entry(path):  # path relative to the manifest, so the roster can be frozen on one machine and checked on another
        rel = os.path.relpath(Path(path).resolve(), root)
        return {"file": rel, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "train": {n: entry(p) for n, p in args.train},
        "heldout": {args.heldout[0]: entry(args.heldout[1])},
    }
    if args.data:
        # Addendum 3: refuse to freeze unless every generated set passes spec section 6, is deterministic across hash
        # seeds, and is within the validity kill line; hash the shipped item files and the harness.
        import json

        bad, sets = [], {}
        for rep in sorted(Path(args.data).glob("*/*/report.json")):
            r = json.loads(rep.read_text())
            tag = f"{rep.parent.parent.name}/{rep.parent.name}"
            fails = [k for k, ok in r.get("spec_minimums", {}).items() if not ok]
            if not r.get("spec_minimums"):
                fails.append("no spec_minimums in report")
            if not r.get("deterministic"):
                fails.append("not deterministic")
            if r.get("disagreement_rate", 1) > 0.20:
                fails.append(f"disagreement {r.get('disagreement_rate')}")
            if fails:
                bad.append(f"{tag}: {fails}")
            sets[tag] = {"items": entry(rep.parent / "items.jsonl"), "report": entry(rep)}
        if not sets:
            raise SystemExit(f"no report.json under {args.data}")
        if bad:
            raise SystemExit("refusing to freeze (Addendum 3):\n  " + "\n  ".join(bad))
        here = Path(__file__).resolve().parent
        manifest["data"] = sets
        manifest["harness"] = {f: entry(here / f) for f in ("validate.py", "_gen_runner.py", "reference.py", "skills.py",
                                                            "build_sft.py", "eval.py", "spec_tz.md", "plan.md")}
    write_json(args.out, manifest)
    blob = Path(args.out).read_bytes()
    print(f"wrote {args.out}; manifest sha256 {hashlib.sha256(blob).hexdigest()} (record this before training)")


if __name__ == "__main__":
    main()
