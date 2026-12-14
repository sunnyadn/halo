"""Skill registry and shared I/O for the harness: each skill module exposes the same hooks as reference.py."""

import json
from pathlib import Path

import reference
import reference_skill2

import reference_worked  # noqa: E402  (worked-solution variant of tz: step-by-step target, same answers)

SKILLS = {"tz": reference, "tz_worked": reference_worked, "dates": reference_skill2}


def get_skill(name: str):
    if name not in SKILLS:
        raise SystemExit(f"unknown skill {name!r}; choose from {sorted(SKILLS)}")
    return SKILLS[name]


def user_message(skill, prompt: str) -> str:
    """Exactly what the model sees, in training and in evaluation."""
    return prompt.rstrip() + skill.FORMAT_INSTRUCTION


def extract_answer(text: str):
    """Last top-level JSON object in a model reply (None if there is none)."""
    dec = json.JSONDecoder()
    found = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", end)
    return found


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def shuffled(items, salt: str = "order-v1") -> list[dict]:
    """Fixed-order shuffle by sha256(salt|key): same on every machine and Python. Applied before any truncation, so a
    generator that emits items in stages (e.g. all no-slot items first) does not skew the first N (Addendum 3)."""
    import hashlib

    return sorted(items, key=lambda it: hashlib.sha256(f"{salt}|{it['key']}".encode()).hexdigest())
