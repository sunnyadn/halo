```python
# Python 3.12; standard library only.
# Answers are computed by scanning consecutive UTC quarter-hour intervals.
# Every availability boundary and clock change lies on this grid.
# Positive cases are constructed using witnesses, then solved independently.
# Each complete block of 20 contains exactly three verified no-slot cases.
# Six out of ten cases place the organizer on or beside a discovered clock change.

from datetime import date, datetime, timedelta
from functools import lru_cache
import random
from zoneinfo import ZoneInfo


_ZONES = tuple("""UTC
Europe/London Europe/Dublin Europe/Lisbon Europe/Paris Europe/Berlin Europe/Madrid Europe/Rome Europe/Amsterdam
Europe/Athens Europe/Helsinki Europe/Kyiv Europe/Istanbul Europe/Moscow Atlantic/Azores
Africa/Cairo Africa/Johannesburg Africa/Lagos Africa/Nairobi Asia/Jerusalem Asia/Tehran Asia/Dubai
Asia/Karachi Asia/Kolkata Asia/Kathmandu Asia/Dhaka Asia/Bangkok Asia/Singapore Asia/Shanghai Asia/Hong_Kong
Asia/Tokyo Asia/Seoul
Australia/Perth Australia/Eucla Australia/Darwin Australia/Adelaide Australia/Brisbane Australia/Sydney
Australia/Lord_Howe Pacific/Auckland Pacific/Chatham Pacific/Honolulu Pacific/Kiritimati Pacific/Pago_Pago
America/St_Johns America/Halifax America/New_York America/Toronto America/Chicago America/Denver America/Phoenix
America/Los_Angeles America/Anchorage America/Mexico_City America/Havana America/Bogota America/Sao_Paulo
America/Argentina/Buenos_Aires America/Santiago""".split())

_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_LONG_DAYS = (
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
)
_NAMES = (
    "Amara", "Boris", "Chloe", "Diego", "Elena", "Farid", "Greta", "Heidi",
    "Irene", "Jamal", "Keiko", "Laila", "Marek", "Nadia", "Oscar", "Priya",
    "Quinn", "Ruben", "Sofia", "Tariq", "Ulani", "Vijay", "Wendy", "Xenia",
    "Yasmin", "Zubin", "Aisha", "Bruno", "Celia", "Dmitri", "Felix", "Gavin",
    "Hana", "Idris", "Jules", "Kiran", "Leila", "Nico", "Paola", "Soren",
)
_STEP = timedelta(minutes=15)
_DAY = timedelta(days=1)
_FIRST = date(2025, 1, 1)
_LAST = date(2027, 12, 31)
_UTC = ZoneInfo("UTC")

_OFFICES = (
    (420, 900), (480, 960), (480, 1020), (510, 1050), (540, 1020),
    (540, 1080), (600, 1080), (360, 840), (0, 480), (960, 1425),
)
_TOPICS = (
    "project check-in", "design review", "research planning meeting",
    "client handoff", "interview panel", "team workshop", "editorial meeting",
    "technical consultation", "release planning session", "study briefing",
)


def _hhmm(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _minute(text):
    return int(text[:2]) * 60 + int(text[3:])


def _midnight(day):
    return datetime(day.year, day.month, day.day, tzinfo=_UTC)


@lru_cache(maxsize=1)
def _resources():
    zones = {name: ZoneInfo(name) for name in _ZONES}
    events = []
    first = _midnight(_FIRST)
    stop = _midnight(_LAST + _DAY)
    stride = timedelta(hours=6)

    for name in _ZONES:
        zone = zones[name]
        left = first
        old = left.astimezone(zone).utcoffset()
        while left < stop:
            right = min(left + stride, stop)
            new = right.astimezone(zone).utcoffset()
            if new != old:
                lo, hi = left, right
                while hi - lo > _STEP:
                    half = ((hi - lo) // _STEP) // 2
                    middle = lo + half * _STEP
                    if middle.astimezone(zone).utcoffset() == old:
                        lo = middle
                    else:
                        hi = middle

                before = (hi - _STEP).astimezone(zone).utcoffset()
                after = hi.astimezone(zone).utcoffset()
                change = int((after - before).total_seconds() // 60)
                local_day = hi.astimezone(zone).date()
                if _FIRST <= local_day <= _LAST:
                    events.append((name, hi, change))
            left, old = right, new

    return zones, tuple(events)


def _solve(problem, zones):
    day = date.fromisoformat(problem["date"])
    needed = problem["duration_min"] // 15
    records = []

    for person in problem["participants"]:
        mask = sum(1 << _DAYS.index(d) for d in person["days"])
        records.append((
            zones[person["zone"]],
            _minute(person["start"]),
            _minute(person["end"]),
            mask,
        ))

    # Filtering converted dates avoids assuming that local midnight exists.
    # This range contains the complete organizer day for every permitted zone.
    t = _midnight(day) - _DAY
    run = 0

    for unused in range(288):
        good = True
        for index, (zone, lo, hi, mask) in enumerate(records):
            local = t.astimezone(zone)
            wall = local.hour * 60 + local.minute
            if (
                (index == 0 and local.date() != day)
                or not (mask & (1 << local.weekday()))
                or not (lo <= wall < hi)
            ):
                good = False
                break

        run = run + 1 if good else 0
        if run == needed:
            start = t - (needed - 1) * _STEP
            return {
                "start_utc": start.strftime("%Y-%m-%dT%H:%MZ"),
                "local_starts": [
                    start.astimezone(record[0]).isoformat(timespec="minutes")
                    for record in records
                ],
            }
        t += _STEP

    return {"start_utc": None, "local_starts": None}


def _span(start, length, zone):
    """Find the wall-clock envelope of a witness without crossing a local date."""
    day = None
    lo, hi = 1440, -1

    for k in range(length // 15):
        local = (start + k * _STEP).astimezone(zone)
        if day is None:
            day = local.date()
        elif local.date() != day:
            return None
        wall = local.hour * 60 + local.minute
        lo, hi = min(lo, wall), max(hi, wall + 15)

    if hi > 1425:
        return None
    return day, lo, hi


def _names(rng, count):
    pool = list(_NAMES)
    rng.shuffle(pool)
    chosen = []

    for name in pool:
        if all(name not in other and other not in name for other in chosen):
            chosen.append(name)
            if len(chosen) == count:
                return chosen

    raise RuntimeError("Insufficient distinct names")


def _working_days(rng, weekday):
    patterns = (
        (0, 1, 2, 3, 4),
        (1, 2, 3, 4, 5),
        (0, 1, 2, 3, 4, 5, 6),
        (5, 6),
        (0, 2, 4),
        (1, 3, 5),
        (weekday,),
    )
    choices = [p for p in patterns if weekday in p]

    if rng.random() < 0.8:
        selected = rng.choice(choices)
    else:
        selected = tuple(
            j for j in range(7)
            if j == weekday or rng.random() < 0.55
        )

    return [_DAYS[j] for j in range(7) if j in selected]


def _positive(rng, day, org_name, count, length, event, zones):
    org = zones[org_name]
    exact_event = (
        event is not None
        and event[1].astimezone(org).date() == day
    )
    second_fold = False

    # A peer opening at the second occurrence can exclude the first occurrence.
    if exact_event and event[2] < 0 and rng.random() < 0.5:
        anchor = event[1]
        local = anchor.astimezone(org)
        room = 1425 - (local.hour * 60 + local.minute)
        limit = min(-event[2], room, 240)
        if limit >= 15:
            fold_length = 15 * rng.randint(1, limit // 15)
            org_span = _span(anchor, fold_length, org)
            utc_span = _span(anchor, fold_length, zones["UTC"])
            if org_span is not None and utc_span is not None:
                length = fold_length
                second_fold = True

    if not second_fold:
        midnight = _midnight(day)
        office_witness = not exact_event and rng.random() < 0.75

        for attempt in range(256):
            if exact_event and attempt < 24:
                anchor = event[1] + rng.randint(-length // 15, 1) * _STEP
            else:
                anchor = midnight + rng.randrange(-96, 192) * _STEP

            org_span = _span(anchor, length, org)
            if (
                org_span is not None
                and org_span[0] == day
                and (
                    not office_witness
                    or 480 <= org_span[1] < org_span[2] <= 1080
                )
            ):
                break
        else:
            # A finite fallback prevents unlucky random draws from failing.
            for k in range(-96, 192):
                anchor = midnight + k * _STEP
                org_span = _span(anchor, length, org)
                if org_span is not None and org_span[0] == day:
                    break
            else:
                raise RuntimeError("No organizer witness")

    selected = [(org_name, org_span)]
    if second_fold:
        selected.append(("UTC", utc_span))

    pool = [
        name for name in _ZONES
        if name not in [entry[0] for entry in selected]
    ]
    rng.shuffle(pool)

    for name in pool:
        if len(selected) == count:
            break
        span = _span(anchor, length, zones[name])
        if span is not None:
            selected.append((name, span))

    # Sharing a zone is permitted.
    while len(selected) < count:
        selected.append((org_name, org_span))

    names = _names(rng, count)
    participants = []

    for j, ((zone_name, span), name) in enumerate(zip(selected, names)):
        local_day, lo, hi = span

        if second_fold and j < 2:
            start, end = lo, hi
        else:
            fitting = [
                (a, b) for a, b in _OFFICES
                if a <= lo and hi <= b
            ]
            if fitting and rng.random() < 0.5:
                start, end = rng.choice(fitting)
            else:
                pads = (0, 0, 1, 2, 4, 8, 12, 16)
                if exact_event and j == 0:
                    pads = (0, 0, 1, 2, 4)
                start = max(0, lo - 15 * rng.choice(pads))
                end = min(1425, hi + 15 * rng.choice(pads))

        participants.append({
            "name": name,
            "zone": zone_name,
            "start": _hhmm(start),
            "end": _hhmm(end),
            "days": _working_days(rng, local_day.weekday()),
        })

    return {
        "date": day.isoformat(),
        "duration_min": length,
        "participants": participants,
    }


def _negative(rng, problem, event, zones):
    day = date.fromisoformat(problem["date"])
    org = problem["participants"][0]
    zone = zones[org["zone"]]
    clock_case = False

    if event is not None and event[1].astimezone(zone).date() == day:
        instant, change = event[1], event[2]
        before = (instant - _STEP).astimezone(zone)
        after = instant.astimezone(zone)
        a = after.hour * 60 + after.minute

        if change > 0 and before.date() == after.date():
            lo = before.hour * 60 + before.minute
            hi = a + 15
            if 0 <= lo < hi <= 1425:
                org["start"], org["end"] = _hhmm(lo), _hhmm(hi)
                problem["duration_min"] = 45
                clock_case = True
        elif change <= -30:
            width = max(15, (-change // 30) * 15)
            if a + width <= 1425 and width + 15 <= 240:
                org["start"], org["end"] = _hhmm(a), _hhmm(a + width)
                problem["duration_min"] = width + 15
                clock_case = True

        if clock_case:
            org["days"] = [_DAYS[day.weekday()]]
            answer = _solve(problem, zones)
            if answer["start_utc"] is None:
                return problem, answer

    mode = rng.randrange(5 if event is None else 4)

    if mode == 4:
        # Matching weekday office schedules on opposite sides of the date line.
        monday = day - timedelta(days=day.weekday())
        if monday < _FIRST:
            monday += 7 * _DAY
        problem["date"] = monday.isoformat()

        org["zone"], problem["participants"][1]["zone"] = rng.choice((
            ("Pacific/Auckland", "Pacific/Honolulu"),
            ("Pacific/Kiritimati", "Pacific/Pago_Pago"),
        ))
        for person in problem["participants"][:2]:
            person["start"], person["end"] = "09:00", "17:00"
            person["days"] = list(_DAYS[:5])

    elif mode == 0:
        org["days"] = [
            _DAYS[j] for j in range(7) if j != day.weekday()
        ]

    elif mode == 1 and problem["duration_min"] > 15:
        lo = rng.choice((600, 720, 780, 900))
        org["start"] = _hhmm(lo)
        org["end"] = _hhmm(lo + problem["duration_min"] - 15)

    elif mode == 2:
        person = rng.choice(problem["participants"][1:])
        person["days"] = [_DAYS[rng.randrange(7)]]

    else:
        person = problem["participants"][1]
        org["start"], org["end"] = "06:00", "10:00"
        person["zone"] = org["zone"]
        person["start"], person["end"] = "10:00", "16:00"

    answer = _solve(problem, zones)

    if answer["start_utc"] is not None:
        person = problem["participants"][1]
        org["start"], org["end"] = "07:00", "11:00"
        person["zone"] = org["zone"]
        person["start"], person["end"] = "11:00", "18:00"
        answer = _solve(problem, zones)

    if answer["start_utc"] is not None:
        raise RuntimeError("Failed to construct a no-slot problem")

    return problem, answer


def _prompt(rng, problem):
    length, day = problem["duration_min"], problem["date"]
    topic = rng.choice(_TOPICS)
    openings = (
        f"Please find the earliest opening for a {length}-minute {topic} "
        f"on {day}, using the organizer's calendar date.",

        f"We need a {length}-minute {topic} on {day} in the organizer's "
        f"calendar. What is the earliest time that works for everyone?",

        f"Can you arrange a {length}-minute {topic} for {day} on the "
        f"organizer's calendar, as early as everyone's availability allows?",

        f"I am coordinating a {length}-minute {topic} for {day}, the "
        f"organizer's calendar date. Please find the earliest shared opening.",
    )
    lines = [rng.choice(openings)]
    style = rng.randrange(3)

    for j, person in enumerate(problem["participants"]):
        role = "organizer" if j == 0 else "participant"
        days = ", ".join(
            _LONG_DAYS[_DAYS.index(d)] for d in person["days"]
        )

        if style == 0:
            lines.append(
                f"{person['name']} ({role}): {person['zone']}; local "
                f"working hours {person['start']} to {person['end']}; "
                f"working days: {days}."
            )
        elif style == 1:
            lines.append(
                f"{person['name']} is the {role}, based in "
                f"{person['zone']}, and works locally from "
                f"{person['start']} to {person['end']} on {days}."
            )
        else:
            lines.append(
                f"- {person['name']} — {role}; time zone "
                f"{person['zone']}; local schedule "
                f"{person['start']}–{person['end']}; days worked: {days}."
            )

    return "\n".join(lines)


def _key(problem):
    return (
        problem["date"],
        problem["duration_min"],
        tuple(
            (p["name"], p["zone"], p["start"], p["end"], tuple(p["days"]))
            for p in problem["participants"]
        ),
    )


def generate(n: int, seed: int) -> list[dict]:
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if n == 0:
        return []

    rng = random.Random(seed)
    zones, cached_events = _resources()
    events = list(cached_events)
    rng.shuffle(events)

    lengths = list(range(15, 241, 15))
    rng.shuffle(lengths)
    results, seen = [], set()

    while len(results) < n:
        i = len(results)
        near_change = i % 10 < 6
        negative = (i + i // 20) % 20 in (2, 8, 15)
        count = 2 + (i + i // 5) % 5
        length = lengths[i % len(lengths)]

        if near_change:
            event_index = (i // 10) * 6 + i % 10
            event = events[event_index % len(events)]
            org_name = event[0]
            day = event[1].astimezone(zones[org_name]).date()

            if i % 4 == 1:
                candidate = day + timedelta(days=rng.choice((-1, 1)))
                if _FIRST <= candidate <= _LAST:
                    day = candidate
        else:
            event = None
            org_index = (i // 10) * 4 + i % 10 - 6
            org_name = _ZONES[org_index % len(_ZONES)]
            year = 2025 + (i // 10) % 3
            day = date(year, 1, 1) + timedelta(days=rng.randrange(365))

        problem = _positive(
            rng, day, org_name, count, length, event, zones
        )

        if negative:
            problem, answer = _negative(rng, problem, event, zones)
        else:
            answer = _solve(problem, zones)
            if answer["start_utc"] is None:
                raise RuntimeError("Witness was not feasible")

        key = _key(problem)
        if key in seen:
            continue
        seen.add(key)

        results.append({
            "prompt": _prompt(rng, problem),
            "problem": problem,
            "answer": answer,
        })

    return results
```