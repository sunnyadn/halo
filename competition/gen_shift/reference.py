"""Reference solver for skill 1 (tz_meeting): earliest common meeting slot across IANA zones, DST included.
spec_tz.md is the authority: where this file and the spec differ, this file is the bug. Zone data comes only from
the tzdata wheel pinned in uv.lock (host zoneinfo is ignored)."""

from __future__ import annotations

import hashlib
import json
import re
import zoneinfo
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# Ignore the host's /usr/share/zoneinfo: only the tzdata wheel pinned in uv.lock is used.
zoneinfo.reset_tzpath(to=[])

SKILL = "tz_meeting"

ALLOWED_ZONES = (
    "UTC",
    # Europe / Africa / Middle East
    "Europe/London", "Europe/Dublin", "Europe/Lisbon", "Europe/Paris", "Europe/Berlin", "Europe/Madrid",
    "Europe/Rome", "Europe/Amsterdam", "Europe/Athens", "Europe/Helsinki", "Europe/Kyiv", "Europe/Istanbul",
    "Europe/Moscow", "Atlantic/Azores", "Africa/Cairo", "Africa/Johannesburg", "Africa/Lagos", "Africa/Nairobi",
    "Asia/Jerusalem", "Asia/Tehran", "Asia/Dubai",
    # Asia
    "Asia/Karachi", "Asia/Kolkata", "Asia/Kathmandu", "Asia/Dhaka", "Asia/Bangkok", "Asia/Singapore",
    "Asia/Shanghai", "Asia/Hong_Kong", "Asia/Tokyo", "Asia/Seoul",
    # Oceania
    "Australia/Perth", "Australia/Eucla", "Australia/Darwin", "Australia/Adelaide", "Australia/Brisbane",
    "Australia/Sydney", "Australia/Lord_Howe", "Pacific/Auckland", "Pacific/Chatham", "Pacific/Honolulu",
    "Pacific/Kiritimati", "Pacific/Pago_Pago",
    # Americas
    "America/St_Johns", "America/Halifax", "America/New_York", "America/Toronto", "America/Chicago",
    "America/Denver", "America/Phoenix", "America/Los_Angeles", "America/Anchorage", "America/Mexico_City",
    "America/Havana", "America/Bogota", "America/Sao_Paulo", "America/Argentina/Buenos_Aires",
    "America/Santiago",
)
DATE_MIN = date(2025, 1, 1)
DATE_MAX = date(2027, 12, 31)
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MIN_PARTICIPANTS, MAX_PARTICIPANTS = 2, 6
MIN_DURATION, MAX_DURATION = 15, 240
GRID_MIN = 15

FORMAT_INSTRUCTION = (
    "\n\n"
    "Rules: the search day is the given calendar date in the time zone of the first participant listed "
    "(the organizer). The meeting must start and end within that day in the organizer's zone. A participant is "
    "available at a moment when, on their own local wall clock, the local date falls on one of their working "
    "days and the local time is at or after their start time and before their end time (start inclusive, end "
    "exclusive). Clock changes count: a wall time skipped by a daylight-saving change never happens, and a "
    "repeated wall time happens twice. Meeting starts are on a 15-minute grid of UTC (minute 00, 15, 30 or 45). "
    "Find the earliest start at which every participant is available for the whole meeting.\n"
    "Answer with only a JSON object and no other text, in this form:\n"
    '{"start_utc": "YYYY-MM-DDTHH:MMZ", "local_starts": ["YYYY-MM-DDTHH:MM+HH:MM", ...]}\n'
    "start_utc is the meeting start in UTC. local_starts lists the same moment as each participant's local "
    "date and time with that participant's UTC offset at that moment, in the order the participants were "
    'listed. If no start works, answer {"start_utc": null, "local_starts": null}.'
)

_HHMM = re.compile(r"^([01]\d|2[0-3]):(00|15|30|45)$")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


# ----------------------------------------------------------------------------------------------------------------
# Problem validation
# ----------------------------------------------------------------------------------------------------------------


def _minutes(hhmm: str) -> int:
    m = _HHMM.match(hhmm)
    if not m:
        raise ValueError(f"time {hhmm!r} is not HH:MM with minutes in 00/15/30/45")
    return int(m.group(1)) * 60 + int(m.group(2))


def validate_problem(problem: dict) -> None:
    """Raise ValueError if `problem` is outside the spec (keys, ranges, whitelist)."""
    if not isinstance(problem, dict):
        raise ValueError("problem is not an object")
    if set(problem) != {"date", "duration_min", "participants"}:
        raise ValueError(f"problem keys must be date, duration_min, participants; got {sorted(problem)}")
    try:
        d = date.fromisoformat(problem["date"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bad date {problem['date']!r}") from exc
    if problem["date"] != d.isoformat() or not DATE_MIN <= d <= DATE_MAX:
        raise ValueError(f"date {problem['date']!r} not YYYY-MM-DD in [{DATE_MIN}, {DATE_MAX}]")
    dur = problem["duration_min"]
    if type(dur) is not int or dur % GRID_MIN or not MIN_DURATION <= dur <= MAX_DURATION:
        raise ValueError(f"duration_min {dur!r} must be an int multiple of 15 in [15, 240]")
    parts = problem["participants"]
    if not isinstance(parts, list) or not MIN_PARTICIPANTS <= len(parts) <= MAX_PARTICIPANTS:
        raise ValueError("participants must be a list of 2..6")
    names = set()
    for p in parts:
        if not isinstance(p, dict) or set(p) != {"name", "zone", "start", "end", "days"}:
            raise ValueError(f"participant keys must be name, zone, start, end, days; got {p!r}")
        if not isinstance(p["name"], str) or not p["name"].strip():
            raise ValueError("participant name must be a non-empty string")
        if p["name"] in names:
            raise ValueError(f"duplicate participant name {p['name']!r}")
        names.add(p["name"])
        if p["zone"] not in ALLOWED_ZONES:
            raise ValueError(f"zone {p['zone']!r} not in the spec whitelist")
        if _minutes(p["start"]) >= _minutes(p["end"]):
            raise ValueError(f"start {p['start']} must be before end {p['end']}")
        days = p["days"]
        if not isinstance(days, list) or not days or len(set(days)) != len(days) or not set(days) <= set(WEEKDAYS):
            raise ValueError(f"days {days!r} must be a non-empty list of distinct Mon..Sun")


# ----------------------------------------------------------------------------------------------------------------
# Interval arithmetic in integer UTC minutes
# ----------------------------------------------------------------------------------------------------------------


def _to_min(dt: datetime) -> int:
    return int((dt - _EPOCH).total_seconds()) // 60


def _from_min(m: int) -> datetime:
    return _EPOCH + timedelta(minutes=m)


def _offset_min(tz: ZoneInfo, m: int) -> int:
    off = _from_min(m).astimezone(tz).utcoffset()
    return int(off.total_seconds()) // 60


def _constant_offset_segments(tz: ZoneInfo, lo: int, hi: int) -> list[tuple[int, int, int]]:
    """Split [lo, hi) into maximal (a, b, offset) pieces of constant UTC offset; transitions located to the minute."""
    segs, a, cur, t = [], lo, _offset_min(tz, lo), lo
    while t < hi - 1:
        nxt = min(t + 60, hi - 1)  # real zones never change offset twice within an hour
        if _offset_min(tz, nxt) == cur:
            t = nxt
            continue
        left, right = t, nxt  # offset(left) == cur != offset(right)
        while right - left > 1:
            mid = (left + right) // 2
            left, right = (mid, right) if _offset_min(tz, mid) == cur else (left, mid)
        segs.append((a, right, cur))
        a, cur, t = right, _offset_min(tz, right), right
    segs.append((a, hi, cur))
    return segs


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(i for i in intervals if i[0] < i[1]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _intersect(x: list[tuple[int, int]], y: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a < b:
            out.append((a, b))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return _merge(out)


def _local_day_minutes(d: date) -> int:
    """Minutes from the epoch to local midnight of `d` read as if it were UTC (wall-clock arithmetic)."""
    return (d - date(1970, 1, 1)).days * 1440


def _wall_set(tz: ZoneInfo, lo: int, hi: int, dates_and_ranges: list[tuple[date, int, int]]) -> list[tuple[int, int]]:
    """Instants in [lo, hi) whose local wall clock falls on date d at a minute-of-day in [s, e), for any listed (d, s, e)."""
    out = []
    for a, b, off in _constant_offset_segments(tz, lo, hi):
        for d, s, e in dates_and_ranges:
            wall0 = _local_day_minutes(d)
            out.append((max(a, wall0 + s - off), min(b, wall0 + e - off)))
    return _merge(out)


def _search_bounds(d: date) -> tuple[int, int]:
    # Every whitelist offset is within [-12h, +15h]; two days of margin covers any local day touching date d.
    base = _local_day_minutes(d)
    return base - 2 * 1440, base + 3 * 1440


def organizer_window(problem: dict) -> list[tuple[int, int]]:
    d = date.fromisoformat(problem["date"])
    lo, hi = _search_bounds(d)
    tz = ZoneInfo(problem["participants"][0]["zone"])
    return _wall_set(tz, lo, hi, [(d, 0, 1440)])


def availability(problem: dict, p: dict) -> list[tuple[int, int]]:
    d = date.fromisoformat(problem["date"])
    lo, hi = _search_bounds(d)
    s, e = _minutes(p["start"]), _minutes(p["end"])
    days = set(p["days"])
    local_dates = [d + timedelta(days=k) for k in range(-2, 3)]
    ranges = [(ld, s, e) for ld in local_dates if WEEKDAYS[ld.weekday()] in days]
    return _wall_set(ZoneInfo(p["zone"]), lo, hi, ranges)


def _fmt_local(m: int, zone: str) -> str:
    dt = _from_min(m).astimezone(ZoneInfo(zone))
    off = int(dt.utcoffset().total_seconds()) // 60
    sign = "+" if off >= 0 else "-"
    off = abs(off)
    return f"{dt:%Y-%m-%dT%H:%M}{sign}{off // 60:02d}:{off % 60:02d}"


def solve(problem: dict) -> dict:
    """Canonical answer for a valid problem: {"start_utc": str|None, "local_starts": list[str]|None}."""
    validate_problem(problem)
    free = organizer_window(problem)
    for p in problem["participants"]:
        free = _intersect(free, availability(problem, p))
    dur = problem["duration_min"]
    for a, b in free:
        t = -(-a // GRID_MIN) * GRID_MIN  # ceil to the UTC 15-minute grid
        if t + dur <= b:
            return {
                "start_utc": f"{_from_min(t):%Y-%m-%dT%H:%M}Z",
                "local_starts": [_fmt_local(t, p["zone"]) for p in problem["participants"]],
            }
    return {"start_utc": None, "local_starts": None}


# ----------------------------------------------------------------------------------------------------------------
# Harness hooks: answer normalisation, prompt checks, dedupe key, item tags
# ----------------------------------------------------------------------------------------------------------------


def _parse_aware(s) -> datetime:
    if not isinstance(s, str):
        raise ValueError(f"expected a datetime string, got {s!r}")
    dt = datetime.fromisoformat(s.strip())
    if dt.tzinfo is None:
        raise ValueError(f"datetime {s!r} has no UTC offset")
    return dt


def normalize_answer(ans) -> tuple:
    """Comparable form of an answer object; raises ValueError if malformed. Equal iff same UTC start and, per
    participant, same instant and same stated offset; formatting (seconds, 'Z' vs '+00:00') does not matter."""
    if not isinstance(ans, dict) or not {"start_utc", "local_starts"} <= set(ans):
        raise ValueError("answer must be an object with start_utc and local_starts")
    start, locs = ans["start_utc"], ans["local_starts"]
    if start is None:
        if locs not in (None, []):
            raise ValueError("start_utc null but local_starts not null")
        return (None,)
    st = _parse_aware(start)
    if st.utcoffset() != timedelta(0):
        raise ValueError("start_utc must be in UTC")
    if not isinstance(locs, list):
        raise ValueError("local_starts must be a list")
    norm = []
    for s in locs:
        dt = _parse_aware(s)
        norm.append((dt.astimezone(timezone.utc).replace(tzinfo=None), dt.utcoffset()))
    return (st.astimezone(timezone.utc).replace(tzinfo=None), tuple(norm))


def primary_field_correct(pred, gold) -> bool:
    """Secondary metric: start_utc alone matches."""
    try:
        p, g = normalize_answer(pred), normalize_answer(gold)
    except ValueError:
        try:
            g = normalize_answer(gold)
            return isinstance(pred, dict) and g == (None,) and pred.get("start_utc") is None
        except ValueError:
            return False
    return p[0] == g[0]


def prompt_literals(problem: dict) -> list[str]:
    """Strings that must appear verbatim in the prompt (spec section 'Prompt')."""
    lits = [problem["date"]]
    for p in problem["participants"]:
        lits += [p["name"], p["zone"], p["start"], p["end"]]
    return lits


_OFFSET_HINT = re.compile(r"\b(?:UTC|GMT)\s*[+\-−]\s*\d")


def prompt_problems(prompt: str, problem: dict) -> list[str]:
    errs = [f"missing literal {s!r}" for s in prompt_literals(problem) if s not in prompt]
    names = [p["name"] for p in problem["participants"]]
    if any(a != b and a in b for a in names for b in names):
        errs.append("a participant name is a substring of another")
    elif all(n in prompt for n in names) and [prompt.index(n) for n in names] != sorted(prompt.index(n) for n in names):
        errs.append("participants are not introduced in problem order")
    if _OFFSET_HINT.search(prompt):
        errs.append("prompt states a UTC/GMT offset")
    if "start_utc" in prompt or "local_starts" in prompt:
        errs.append("prompt describes the output format (the harness appends it)")
    return errs


def problem_key(problem: dict) -> str:
    """Dedupe key: canonical JSON of the problem with day lists sorted (participant order and names kept)."""
    canon = dict(problem)
    canon["participants"] = [
        {**p, "days": sorted(p["days"], key=WEEKDAYS.index)} for p in problem["participants"]
    ]
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def touches_offset_change(problem: dict) -> bool:
    """True if any participant's UTC offset changes within 24h of the organizer's search day."""
    win = organizer_window(problem)
    lo, hi = win[0][0] - 1440, win[-1][1] + 1440
    return any(len(_constant_offset_segments(ZoneInfo(p["zone"]), lo, hi)) > 1 for p in problem["participants"])


def item_tags(problem: dict, answer: dict) -> dict:
    return {
        "no_slot": answer["start_utc"] is None,
        "offset_change_near": touches_offset_change(problem),
        "n_participants": len(problem["participants"]),
        "duration_min": problem["duration_min"],
    }


def answer_json(answer: dict) -> str:
    """The exact assistant text used as the SFT target."""
    return json.dumps({"start_utc": answer["start_utc"], "local_starts": answer["local_starts"]}, ensure_ascii=False)


if __name__ == "__main__":
    import sys

    for line in sys.stdin:
        if line.strip():
            print(json.dumps(solve(json.loads(line))))
