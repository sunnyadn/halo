"""Hand-written example generator for spec_tz.md, used to test the harness end to end on CPU.
It solves items with its own 15-minute scan (it does not import reference.py), so validate.py is a real cross-check.
`style` ("a", "b", "c") changes wording and distribution, standing in for three independent generators."""

import random
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ZONES = (
    "UTC Europe/London Europe/Dublin Europe/Lisbon Europe/Paris Europe/Berlin Europe/Madrid Europe/Rome "
    "Europe/Amsterdam Europe/Athens Europe/Helsinki Europe/Kyiv Europe/Istanbul Europe/Moscow Atlantic/Azores "
    "Africa/Cairo Africa/Johannesburg Africa/Lagos Africa/Nairobi Asia/Jerusalem Asia/Tehran Asia/Dubai "
    "Asia/Karachi Asia/Kolkata Asia/Kathmandu Asia/Dhaka Asia/Bangkok Asia/Singapore Asia/Shanghai Asia/Hong_Kong "
    "Asia/Tokyo Asia/Seoul Australia/Perth Australia/Eucla Australia/Darwin Australia/Adelaide Australia/Brisbane "
    "Australia/Sydney Australia/Lord_Howe Pacific/Auckland Pacific/Chatham Pacific/Honolulu Pacific/Kiritimati "
    "Pacific/Pago_Pago America/St_Johns America/Halifax America/New_York America/Toronto America/Chicago "
    "America/Denver America/Phoenix America/Los_Angeles America/Anchorage America/Mexico_City America/Havana "
    "America/Bogota America/Sao_Paulo America/Argentina/Buenos_Aires America/Santiago"
).split()
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NAMES = ["Ana", "Bilal", "Chen", "Dmitri", "Esi", "Farah", "Goran", "Hiro", "Ines", "Jakub", "Kwame", "Lucia",
         "Mateo", "Noor", "Olga", "Pita", "Quinn", "Rosa", "Sanjay", "Tamar", "Uche", "Vera", "Wen", "Yusuf"]
STYLES = {
    # (participant counts, durations, share of items on an offset-change date)
    "a": ([2, 2, 3, 3, 4], [30, 30, 45, 60, 60, 90], 0.55),
    "b": ([3, 4, 5, 6], [15, 30, 60, 120], 0.5),
    "c": ([2, 3], [30, 60, 90, 120, 180], 0.55),
}
_START, _END = date(2025, 1, 1), date(2027, 12, 31)


def _transition_days():
    out = {}
    for z in ZONES:
        tz, prev, d = ZoneInfo(z), None, _START - timedelta(days=1)
        while d <= _END + timedelta(days=1):
            off = datetime(d.year, d.month, d.day, 12, tzinfo=timezone.utc).astimezone(tz).utcoffset()
            if prev is not None and off != prev:
                for k in (-1, 0, 1):
                    if _START <= d + timedelta(days=k) <= _END:
                        out.setdefault(z, []).append(d + timedelta(days=k))
            prev, d = off, d + timedelta(days=1)
    return out


TRANSITIONS = _transition_days()


def _hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def _solve(problem):
    day = date.fromisoformat(problem["date"])
    dur = problem["duration_min"]
    parts = [(ZoneInfo(p["zone"]), int(p["start"][:2]) * 60 + int(p["start"][3:]),
              int(p["end"][:2]) * 60 + int(p["end"][3:]), set(p["days"])) for p in problem["participants"]]
    org = parts[0][0]

    def free(t):  # every boundary is on the 15-minute UTC grid, so checking quarter starts suffices
        if t.astimezone(org).date() != day:
            return False
        for tz, s, e, days in parts:
            lt = t.astimezone(tz)
            if DAYS[lt.weekday()] not in days or not s <= lt.hour * 60 + lt.minute < e:
                return False
        return True

    t = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=15)
    q = timedelta(minutes=15)
    ok = [free(t + k * q) for k in range(56 * 4 + dur // 15)]
    run = 0
    for k, f in enumerate(ok):
        run = run + 1 if f else 0
        if run == dur // 15:
            st = t + (k - run + 1) * q
            locs = []
            for p in problem["participants"]:
                lt = st.astimezone(ZoneInfo(p["zone"]))
                off = int(lt.utcoffset().total_seconds() // 60)
                locs.append(f"{lt:%Y-%m-%dT%H:%M}{'+' if off >= 0 else '-'}{abs(off) // 60:02d}:{abs(off) % 60:02d}")
            return {"start_utc": f"{st:%Y-%m-%dT%H:%M}Z", "local_starts": locs}
    return {"start_utc": None, "local_starts": None}


def _days_phrase(days):
    idx = sorted(DAYS.index(d) for d in days)
    if len(idx) > 2 and idx == list(range(idx[0], idx[-1] + 1)):
        return f"{DAYS[idx[0]]}-{DAYS[idx[-1]]}"
    return ", ".join(DAYS[i] for i in idx)


def _prompt(problem, style, rng):
    ps = problem["participants"]
    d = date.fromisoformat(problem["date"])
    if style == "a":
        lines = [f"Hi! I'm {ps[0]['name']} ({ps[0]['zone']}) and I want to set up a {problem['duration_min']}-minute "
                 f"call on {d:%A}, {problem['date']} (my calendar). My working hours are {ps[0]['start']} to "
                 f"{ps[0]['end']}, {_days_phrase(ps[0]['days'])}. The others:"]
        lines += [f"- {p['name']} in {p['zone']}: {p['start']}-{p['end']}, {_days_phrase(p['days'])}" for p in ps[1:]]
        lines.append("When is the earliest we can all meet?")
        return "\n".join(lines)
    if style == "b":
        rows = "\n".join(f"{i + 1}. {p['name']} | {p['zone']} | {p['start']}-{p['end']} | {' '.join(p['days'])}"
                         for i, p in enumerate(ps))
        return (f"Scheduling request. Organizer is participant 1. Date: {problem['date']}. "
                f"Length: {problem['duration_min']} min.\nParticipants (name | time zone | hours | days):\n{rows}")
    others = "; ".join(f"{p['name']} works {p['start']}-{p['end']} ({_days_phrase(p['days'])}) in {p['zone']}"
                       for p in ps[1:])
    return (f"{ps[0]['name']} (time zone {ps[0]['zone']}, hours {ps[0]['start']}-{ps[0]['end']}, "
            f"{_days_phrase(ps[0]['days'])}) is organizing a {problem['duration_min']} minute meeting on their "
            f"date {problem['date']}. Also invited: {others}. Find the first slot that works for everyone.")


def _hours(rng):
    r = rng.random()
    if r < 0.35:  # flexible people make cross-continent overlaps possible
        s = rng.choice([0, 5 * 60, 6 * 60, 7 * 60])
        return s, rng.choice([20 * 60, 22 * 60, 23 * 60 + 45])
    if r < 0.8:
        s = rng.choice([7 * 60, 8 * 60, 8 * 60 + 30, 9 * 60, 9 * 60 + 30, 10 * 60])
        return s, s + rng.choice([7 * 60, 8 * 60, 8 * 60 + 30, 9 * 60])
    s = rng.randrange(0, 20 * 4) * 15  # odd hours, often around a clock change
    return s, min(s + rng.randrange(1, 17) * 15, 23 * 60 + 45)


def generate(n, seed, style="a"):
    counts, durs, dst_share = STYLES[style]
    rng = random.Random(f"{style}:{seed}")
    items, seen = [], set()
    want_slot = rng.random() > 0.12
    while len(items) < n:
        k = rng.choice(counts)
        zones = rng.sample(ZONES, k)
        if rng.random() < dst_share:
            z = rng.choice([z for z in zones if z in TRANSITIONS] or [rng.choice(list(TRANSITIONS))])
            if z not in zones:
                zones[rng.randrange(k)] = z
            day = rng.choice(TRANSITIONS[z])
        else:
            day = _START + timedelta(days=rng.randrange((_END - _START).days + 1))
        names = rng.sample(NAMES, k)
        parts = []
        for name, z in zip(names, zones):
            s, e = _hours(rng)
            days = DAYS[:5] if rng.random() < 0.7 else sorted(rng.sample(DAYS, rng.randint(3, 7)), key=DAYS.index)
            parts.append({"name": name, "zone": z, "start": _hm(s), "end": _hm(e), "days": days})
        problem = {"date": day.isoformat(), "duration_min": rng.choice(durs), "participants": parts}
        key = repr(problem)
        if key in seen:
            continue
        answer = _solve(problem)
        if (answer["start_utc"] is not None) != want_slot:  # resample until the planned slot/no-slot kind
            continue
        want_slot = rng.random() > 0.12
        seen.add(key)
        items.append({"prompt": _prompt(problem, style, rng), "problem": problem, "answer": answer})
    return items
