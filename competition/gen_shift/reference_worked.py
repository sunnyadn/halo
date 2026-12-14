"""Worked-solution variant of skill tz (plan.md Addendum 6): same items, scoring and answer; the SFT target is a
reference-written step-by-step conversion followed by the same JSON, and the instruction allows working first."""

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import reference as R
from reference import *  # noqa: F401,F403  (same hooks: normalize_answer, primary_field_correct, item_tags, ...)

FORMAT_INSTRUCTION = R.FORMAT_INSTRUCTION.replace(
    "Answer with only a JSON object and no other text, in this form:",
    "Work it out step by step, then end your reply with the answer as a JSON object in this form:",
)
assert FORMAT_INSTRUCTION != R.FORMAT_INSTRUCTION


def _z(m: int) -> str:
    return f"{R._from_min(m):%Y-%m-%dT%H:%M}Z"


def _off(off: int) -> str:
    sign = "+" if off >= 0 else "-"
    off = abs(off)
    return f"UTC{sign}{off // 60:02d}:{off % 60:02d}"


def _ivs(ivs) -> str:
    return ", ".join(f"{_z(a)} to {_z(b)}" for a, b in ivs) if ivs else "none"


def worked_text(problem: dict, answer: dict) -> str:
    d = date.fromisoformat(problem["date"])
    org = problem["participants"][0]
    win = R.organizer_window(problem)
    lo, hi = win[0][0], win[-1][1]
    lines = [f"Search day: {problem['date']} in {org['zone']}, which is {_ivs(win)}."]
    free = list(win)
    for p in problem["participants"]:
        tz = ZoneInfo(p["zone"])
        segs = R._constant_offset_segments(tz, lo, hi)
        offs = _off(segs[0][2]) if len(segs) == 1 else "; ".join(
            f"{_off(o)} from {_z(a)}" if i else f"{_off(o)} until {_z(b)}" for i, (a, b, o) in enumerate(segs))
        lines.append(f"{p['name']} ({p['zone']}, {offs}), works {p['start']} to {p['end']} local:")
        s, e = R._minutes(p["start"]), R._minutes(p["end"])
        for k in range(-2, 3):
            ld = d + timedelta(days=k)
            day = R._wall_set(tz, lo - 2 * 1440, hi + 2 * 1440, [(ld, 0, 1440)])
            if not R._intersect(day, win):
                continue
            wd = R.WEEKDAYS[ld.weekday()]
            if wd not in set(p["days"]):
                lines.append(f"- {wd} {ld}: not a working day.")
                continue
            work = R._intersect(R._wall_set(tz, lo - 2 * 1440, hi + 2 * 1440, [(ld, s, e)]), win)
            lines.append(f"- {wd} {ld}: within the search day {_ivs(work)}.")
        free = R._intersect(free, R.availability(problem, p))
    lines.append(f"Everyone available: {_ivs(free)}.")
    dur = problem["duration_min"]
    if answer["start_utc"] is None:
        lines.append(f"No 15-minute UTC grid start leaves {dur} minutes inside a common window, so there is no slot.")
    else:
        lines.append(f"Earliest 15-minute UTC grid start with {dur} minutes free: {answer['start_utc']}.")
        lines.append("Local starts: " + "; ".join(
            f"{p['name']} {ls}" for p, ls in zip(problem["participants"], answer["local_starts"])) + ".")
    return "\n".join(lines)


def worked_answer(problem: dict, answer: dict) -> str:
    """SFT target: working, then the exact JSON the plain variant uses."""
    return worked_text(problem, answer) + "\n" + R.answer_json(answer)

SKILL = R.SKILL + "_worked"
