"""Reference solver for skill 2 (date_chain): a start date pushed through a chain of calendar operations.
spec_skill2.md is the authority. Draft: hooks match reference.py so the harness runs unchanged (--skill dates)."""

from __future__ import annotations

import calendar
import hashlib
import json
from datetime import date, timedelta

SKILL = "date_chain"
DATE_MIN, DATE_MAX = date(2000, 1, 1), date(2049, 12, 31)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
OPS = {
    "add_days": "n", "add_weeks": "n", "add_months": "n", "add_years": "n", "add_business_days": "n",
    "next_weekday": "weekday", "previous_weekday": "weekday", "end_of_month": None, "start_of_month": None,
}
MAX_OPS, MAX_ABS_N = 8, 400

FORMAT_INSTRUCTION = (
    "\n\n"
    "Rules: apply the operations in the order given. Months and years keep the day of month, clamped to the last "
    "day of a shorter month. A business day is a day that is not a weekend day and not a listed holiday; adding n "
    "business days moves one calendar day at a time in the direction of n's sign and stops on the n-th business "
    "day reached, not counting the starting day. \"Next\" and \"previous\" weekday never return the same day.\n"
    "Answer with only a JSON object and no other text, in this form:\n"
    '{"date": "YYYY-MM-DD", "weekday": "Mon"}'
)


def validate_problem(problem: dict) -> None:
    if not isinstance(problem, dict) or set(problem) != {"start", "weekend", "holidays", "ops"}:
        raise ValueError("problem keys must be start, weekend, holidays, ops")
    _iso(problem["start"])
    wk = problem["weekend"]
    if not isinstance(wk, list) or len(set(wk)) != len(wk) or not set(wk) <= set(WEEKDAYS) or len(wk) > 3:
        raise ValueError("weekend must be 0..3 distinct weekday names")
    if not isinstance(problem["holidays"], list) or len(problem["holidays"]) > 40:
        raise ValueError("holidays must be a list of at most 40 dates")
    for h in problem["holidays"]:
        _iso(h)
    ops = problem["ops"]
    if not isinstance(ops, list) or not 1 <= len(ops) <= MAX_OPS:
        raise ValueError(f"ops must be a list of 1..{MAX_OPS}")
    for op in ops:
        name = op.get("op") if isinstance(op, dict) else None
        if name not in OPS:
            raise ValueError(f"unknown op {op!r}")
        arg = OPS[name]
        if set(op) != ({"op"} | ({arg} if arg else set())):
            raise ValueError(f"op {name} takes exactly {arg or 'no'} argument")
        if arg == "n" and (type(op["n"]) is not int or abs(op["n"]) > MAX_ABS_N):
            raise ValueError(f"n must be an int with |n| <= {MAX_ABS_N}")
        if arg == "weekday" and op["weekday"] not in WEEKDAYS:
            raise ValueError("weekday must be Mon..Sun")


def _iso(s) -> date:
    d = date.fromisoformat(s) if isinstance(s, str) else None
    if d is None or d.isoformat() != s or not DATE_MIN <= d <= DATE_MAX:
        raise ValueError(f"{s!r} is not YYYY-MM-DD in [{DATE_MIN}, {DATE_MAX}]")
    return d


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def solve(problem: dict) -> dict:
    validate_problem(problem)
    d = _iso(problem["start"])
    weekend = {WEEKDAYS.index(w) for w in problem["weekend"]}
    holidays = {_iso(h) for h in problem["holidays"]}
    for op in problem["ops"]:
        name = op["op"]
        if name == "add_days":
            d += timedelta(days=op["n"])
        elif name == "add_weeks":
            d += timedelta(weeks=op["n"])
        elif name == "add_months":
            d = _add_months(d, op["n"])
        elif name == "add_years":
            d = _add_months(d, 12 * op["n"])
        elif name == "add_business_days":
            if len(weekend) == 7:
                raise ValueError("no business days exist")
            step, left = (1 if op["n"] > 0 else -1), abs(op["n"])
            while left:
                d += timedelta(days=step)
                left -= d.weekday() not in weekend and d not in holidays
        elif name in ("next_weekday", "previous_weekday"):
            target, step = WEEKDAYS.index(op["weekday"]), (1 if name == "next_weekday" else -1)
            d += timedelta(days=step)
            while d.weekday() != target:
                d += timedelta(days=step)
        elif name == "end_of_month":
            d = d.replace(day=calendar.monthrange(d.year, d.month)[1])
        elif name == "start_of_month":
            d = d.replace(day=1)
        if not DATE_MIN <= d <= DATE_MAX:
            raise ValueError(f"intermediate date {d} leaves [{DATE_MIN}, {DATE_MAX}]")
    return {"date": d.isoformat(), "weekday": WEEKDAYS[d.weekday()]}


def normalize_answer(ans) -> tuple:
    if not isinstance(ans, dict) or not {"date", "weekday"} <= set(ans):
        raise ValueError("answer must be an object with date and weekday")
    d = date.fromisoformat(ans["date"]) if isinstance(ans["date"], str) else None
    if d is None or ans["weekday"] not in WEEKDAYS:
        raise ValueError("bad date or weekday")
    return (d, ans["weekday"])


def primary_field_correct(pred, gold) -> bool:
    try:
        return normalize_answer(pred)[0] == normalize_answer(gold)[0]
    except ValueError:
        return False


def prompt_problems(prompt: str, problem: dict) -> list[str]:
    lits = [problem["start"], *problem["holidays"]]
    return [f"missing literal {s!r}" for s in lits if s not in prompt]


def problem_key(problem: dict) -> str:
    canon = {**problem, "weekend": sorted(problem["weekend"], key=WEEKDAYS.index), "holidays": sorted(problem["holidays"])}
    return hashlib.sha256(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


def item_tags(problem: dict, answer: dict) -> dict:
    names = [op["op"] for op in problem["ops"]]
    return {
        "n_ops": len(names),
        "has_business_days": "add_business_days" in names,
        "has_month_clamp": any(n in ("add_months", "add_years") for n in names),
    }


def answer_json(answer: dict) -> str:
    return json.dumps({"date": answer["date"], "weekday": answer["weekday"]})
