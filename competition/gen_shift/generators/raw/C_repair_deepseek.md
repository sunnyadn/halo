```python
"""
Data generator for the tz_meeting skill.

This generator produces items that ask for the earliest meeting start across
multiple time zones. It uses only the Python standard library and zoneinfo for
all time-zone conversions. All randomness is seeded and deterministic.

The generator is designed to produce a varied set of items:
- At least 40% of items are near a DST/offset change in some participant's zone.
- The overall no-feasible-start rate is kept between 5% and 25% (target ~10%).
- The rest are random, with a mix of participant counts, durations, zones, etc.
"""

import random
from datetime import datetime, timedelta, timezone, date, time
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

ZONES = [
    "UTC",
    "Europe/London", "Europe/Dublin", "Europe/Lisbon", "Europe/Paris",
    "Europe/Berlin", "Europe/Madrid", "Europe/Rome", "Europe/Amsterdam",
    "Europe/Athens", "Europe/Helsinki", "Europe/Kyiv", "Europe/Istanbul",
    "Europe/Moscow", "Atlantic/Azores",
    "Africa/Cairo", "Africa/Johannesburg", "Africa/Lagos", "Africa/Nairobi",
    "Asia/Jerusalem", "Asia/Tehran", "Asia/Dubai", "Asia/Karachi",
    "Asia/Kolkata", "Asia/Kathmandu", "Asia/Dhaka", "Asia/Bangkok",
    "Asia/Singapore", "Asia/Shanghai", "Asia/Hong_Kong", "Asia/Tokyo",
    "Asia/Seoul",
    "Australia/Perth", "Australia/Eucla", "Australia/Darwin",
    "Australia/Adelaide", "Australia/Brisbane", "Australia/Sydney",
    "Australia/Lord_Howe", "Pacific/Auckland", "Pacific/Chatham",
    "Pacific/Honolulu", "Pacific/Kiritimati", "Pacific/Pago_Pago",
    "America/St_Johns", "America/Halifax", "America/New_York",
    "America/Toronto", "America/Chicago", "America/Denver", "America/Phoenix",
    "America/Los_Angeles", "America/Anchorage", "America/Mexico_City",
    "America/Havana", "America/Bogota", "America/Sao_Paulo",
    "America/Argentina/Buenos_Aires", "America/Santiago",
]

# A pool of names with no substring relationship among any two.
NAMES = [
    "Ava", "Chen", "Dmitri", "Elena", "Fatima", "Grace", "Hugo", "Iris",
    "Jin", "Kofi", "Lena", "Mina", "Nora", "Omar", "Priya", "Quinn",
    "Ravi", "Sara", "Tariq", "Vera", "Wei", "Ximena", "Yusuf", "Zoe",
    "Amara", "Boris", "Carmen", "Diego", "Elif", "Farid", "Gita", "Hana",
    "Ivan", "Jade", "Kai", "Liam", "Maya", "Nina", "Owen", "Pablo",
    "Qasim", "Rita", "Sam", "Tara", "Umar", "Viktor", "Wendy", "Xander",
    "Yara", "Zane",
]

# ---------------------------------------------------------------------------
# Precompute dates near DST/offset changes for each zone
# ---------------------------------------------------------------------------

def _compute_near_change_map():
    """Return a dict mapping zone name to a sorted list of dates within
    2025-2027 that are within 24 hours of an offset change in that zone."""
    near = {}
    for zone_name in ZONES:
        zone = ZoneInfo(zone_name)
        transition_dates = set()
        prev_offset = None
        d = date(2024, 12, 31)
        end = date(2028, 1, 1)
        while d <= end:
            dt = datetime(d.year, d.month, d.day, 12, 0, tzinfo=zone)
            offset = dt.utcoffset()
            if prev_offset is not None and offset != prev_offset:
                transition_dates.add(d)
            prev_offset = offset
            d += timedelta(days=1)

        near_dates = set()
        for td in transition_dates:
            for delta in (-1, 0, 1):
                nd = td + timedelta(days=delta)
                if date(2025, 1, 1) <= nd <= date(2027, 12, 31):
                    near_dates.add(nd)
        # Sort for deterministic ordering
        near[zone_name] = sorted(near_dates)
    return near

NEAR_CHANGE_MAP = _compute_near_change_map()
DST_PAIRS = [(z, d) for z, dates in NEAR_CHANGE_MAP.items() for d in dates]

# ---------------------------------------------------------------------------
# Time-zone / answer helpers
# ---------------------------------------------------------------------------

def _first_utc_ge(target_date: date, zone: ZoneInfo) -> datetime:
    """Return the first UTC instant whose local date in `zone` is >= target_date."""
    low = datetime(target_date.year, target_date.month, target_date.day,
                   tzinfo=timezone.utc) - timedelta(days=3)
    high = low + timedelta(days=7)
    low_ts = int(low.timestamp())
    high_ts = int(high.timestamp())

    while low_ts < high_ts:
        mid_ts = (low_ts + high_ts) // 2
        mid = datetime.fromtimestamp(mid_ts, tz=timezone.utc)
        if mid.astimezone(zone).date() >= target_date:
            high_ts = mid_ts
        else:
            low_ts = mid_ts + 1

    return datetime.fromtimestamp(low_ts, tz=timezone.utc)


def _ceil_to_grid(utc_dt: datetime) -> datetime:
    """Round a UTC datetime up to the next 15-minute grid point."""
    ts = int(utc_dt.timestamp())
    rem = ts % 900
    if rem:
        ts += 900 - rem
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _format_local(local_dt: datetime) -> str:
    """Format a local datetime with its UTC offset as required by the spec."""
    offset = local_dt.utcoffset()
    total_seconds = int(offset.total_seconds())
    sign = '+' if total_seconds >= 0 else '-'
    total_seconds = abs(total_seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    return f"{local_dt.strftime('%Y-%m-%dT%H:%M')}{sign}{hours:02d}:{minutes:02d}"


def compute_answer(problem: dict) -> dict:
    """Compute the earliest feasible start for a problem."""
    participants = problem['participants']
    org_zone = ZoneInfo(participants[0]['zone'])
    date_str = problem['date']
    duration = problem['duration_min']

    year, month, day = map(int, date_str.split('-'))
    d = date(year, month, day)

    # Search window in organizer's zone: [start_utc, end_utc)
    start_utc = _first_utc_ge(d, org_zone)
    end_utc = _first_utc_ge(d + timedelta(days=1), org_zone)

    # Build the list of UTC 15-minute grid points inside the search window.
    grid = []
    t = _ceil_to_grid(start_utc)
    while t < end_utc:
        grid.append(t)
        t += timedelta(minutes=15)

    if not grid:
        return {"start_utc": None, "local_starts": None}

    # Precompute availability of each participant at every grid point.
    avail = []
    for p in participants:
        zone = ZoneInfo(p['zone'])
        days = set(p['days'])
        start_time = time.fromisoformat(p['start'])
        end_time = time.fromisoformat(p['end'])
        row = []
        for utc_dt in grid:
            local = utc_dt.astimezone(zone)
            wd = WEEKDAYS[local.weekday()]
            ok = wd in days and start_time <= local.time() < end_time
            row.append(ok)
        avail.append(row)

    steps = duration // 15
    for i in range(len(grid)):
        if i + steps > len(grid):
            break
        candidate_end = grid[i] + timedelta(minutes=duration)
        if candidate_end > end_utc:
            continue
        if all(avail[p][j] for p in range(len(participants)) for j in range(i, i + steps)):
            start = grid[i]
            local_starts = []
            for p in participants:
                local_dt = start.astimezone(ZoneInfo(p['zone']))
                local_starts.append(_format_local(local_dt))
            return {
                "start_utc": start.strftime('%Y-%m-%dT%H:%M') + 'Z',
                "local_starts": local_starts,
            }

    return {"start_utc": None, "local_starts": None}


# ---------------------------------------------------------------------------
# Problem generation helpers
# ---------------------------------------------------------------------------

def _random_working_hours(rng: random.Random) -> tuple[str, str]:
    """Return a random (start, end) pair of HH:MM strings."""
    while True:
        start_hour = rng.randint(0, 22)
        start_min = rng.choice([0, 15, 30, 45])
        end_hour = rng.randint(start_hour, 23)
        end_min = rng.choice([0, 15, 30, 45])
        if end_hour == start_hour and end_min <= start_min:
            continue
        if end_hour == 23 and end_min > 45:
            continue
        start_str = f"{start_hour:02d}:{start_min:02d}"
        end_str = f"{end_hour:02d}:{end_min:02d}"
        return start_str, end_str


def _random_days(rng: random.Random) -> list[str]:
    """Return a sorted, non-empty list of working days."""
    r = rng.random()
    if r < 0.6:
        days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    elif r < 0.8:
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    else:
        k = rng.randint(1, 7)
        days = rng.sample(WEEKDAYS, k)
    return sorted(days)


def _random_duration(rng: random.Random) -> int:
    """Return a random meeting duration (multiple of 15, 15..240)."""
    return rng.choice([15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240])


def _random_date(rng: random.Random) -> date:
    """Return a random date between 2025-01-01 and 2027-12-31."""
    start = date(2025, 1, 1)
    end = date(2027, 12, 31)
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _problem_signature(problem: dict) -> tuple:
    """Return a hashable signature that uniquely identifies a problem."""
    parts = [problem['date'], problem['duration_min']]
    for p in problem['participants']:
        parts.append((p['name'], p['zone'], p['start'], p['end'], tuple(p['days'])))
    return tuple(parts)


def _generate_dst_near_with_slot(rng: random.Random, max_attempts=5):
    """Generate a problem where at least one participant's zone is near a DST
    change, and try to make it have a feasible start. Returns (problem, answer)."""
    for _ in range(max_attempts):
        zone, d = rng.choice(DST_PAIRS)
        num = rng.randint(2, 6)
        names = rng.sample(NAMES, num)
        participants = []
        # Organizer: use the DST-near zone and give all-day availability to
        # greatly increase the chance of a slot.
        participants.append({
            "name": names[0],
            "zone": zone,
            "start": "00:00",
            "end": "23:45",
            "days": sorted(WEEKDAYS),
        })
        for i in range(1, num):
            p_zone = rng.choice(ZONES)
            start, end = _random_working_hours(rng)
            days = _random_days(rng)
            participants.append({
                "name": names[i],
                "zone": p_zone,
                "start": start,
                "end": end,
                "days": days,
            })
        # Use a relatively short duration to increase overlap chance.
        duration = rng.choice([15, 30, 45, 60, 75, 90, 105, 120])
        problem = {
            "date": d.isoformat(),
            "duration_min": duration,
            "participants": participants,
        }
        ans = compute_answer(problem)
        if ans['start_utc'] is not None:
            return problem, ans
        # If no slot, try again.
    # If all attempts fail, return the last one (will be no-slot)
    return problem, ans


def _generate_forced_no_slot(rng: random.Random) -> dict:
    """Generate a problem that is guaranteed to have no feasible start."""
    num = rng.randint(2, 6)
    names = rng.sample(NAMES, num)
    org_zone = rng.choice(ZONES)
    d = _random_date(rng)
    duration = _random_duration(rng)

    # Compute the search window in the organizer's zone.
    org_zone_info = ZoneInfo(org_zone)
    start_utc = _first_utc_ge(d, org_zone_info)
    end_utc = _first_utc_ge(d + timedelta(days=1), org_zone_info)

    participants = []
    # Organizer: available every day to avoid trivial no-slot from organizer.
    start, end = _random_working_hours(rng)
    org_days = sorted(WEEKDAYS)
    participants.append({
        "name": names[0],
        "zone": org_zone,
        "start": start,
        "end": end,
        "days": org_days,
    })

    # Choose one other participant to be completely unavailable during the search window.
    unavailable_idx = rng.randint(1, num - 1)
    for i in range(1, num):
        p_zone = rng.choice(ZONES)
        start, end = _random_working_hours(rng)
        if i == unavailable_idx:
            # Compute which weekdays occur in this participant's zone during the search window.
            p_zone_info = ZoneInfo(p_zone)
            start_local_date = start_utc.astimezone(p_zone_info).date()
            end_local_date = (end_utc - timedelta(seconds=1)).astimezone(p_zone_info).date()
            present_weekdays = set()
            cur = start_local_date
            while cur <= end_local_date:
                present_weekdays.add(WEEKDAYS[cur.weekday()])
                cur += timedelta(days=1)
            choices = [wd for wd in WEEKDAYS if wd not in present_weekdays]
            days = [rng.choice(choices)]
        else:
            days = _random_days(rng)
        participants.append({
            "name": names[i],
            "zone": p_zone,
            "start": start,
            "end": end,
            "days": days,
        })

    return {
        "date": d.isoformat(),
        "duration_min": duration,
        "participants": participants,
    }


def _generate_guaranteed_slot(rng: random.Random) -> dict:
    """Generate a problem that is guaranteed to have a feasible start.
    All participants are in UTC with all-day availability and a short duration."""
    num = rng.randint(2, 6)
    names = rng.sample(NAMES, num)
    participants = []
    for i in range(num):
        participants.append({
            "name": names[i],
            "zone": "UTC",
            "start": "00:00",
            "end": "23:45",
            "days": sorted(WEEKDAYS),
        })
    d = _random_date(rng)
    duration = rng.choice([15, 30, 45, 60])
    return {
        "date": d.isoformat(),
        "duration_min": duration,
        "participants": participants,
    }


def _generate_random(rng: random.Random) -> dict:
    """Generate a completely random problem."""
    num = rng.randint(2, 6)
    names = rng.sample(NAMES, num)
    participants = []
    for i in range(num):
        p_zone = rng.choice(ZONES)
        start, end = _random_working_hours(rng)
        days = _random_days(rng)
        participants.append({
            "name": names[i],
            "zone": p_zone,
            "start": start,
            "end": end,
            "days": days,
        })
    d = _random_date(rng)
    duration = _random_duration(rng)
    return {
        "date": d.isoformat(),
        "duration_min": duration,
        "participants": participants,
    }


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------

def _make_prompt(problem: dict, rng: random.Random) -> str:
    """Create a natural-language prompt containing all required verbatim strings."""
    date = problem['date']
    duration = problem['duration_min']
    participants = problem['participants']
    organizer = participants[0]

    template = rng.choice([1, 2, 3])

    if template == 1:
        lines = [
            f"Organizer {organizer['name']} (time zone {organizer['zone']}) needs to schedule a {duration}-minute meeting on {date}. The participants and their availability are:"
        ]
        for p in participants:
            days_str = ", ".join(p['days'])
            lines.append(f"- {p['name']}: time zone {p['zone']}, working hours {p['start']} to {p['end']}, on {days_str}.")
        lines.append("Please find the earliest time at which all participants can meet.")
        return "\n".join(lines)

    elif template == 2:
        lines = [
            f"On {date}, {organizer['name']} (the organizer, in {organizer['zone']}) is arranging a {duration}-minute meeting.",
            "The participants are:"
        ]
        for p in participants:
            days_str = ", ".join(p['days'])
            lines.append(f"{p['name']}: zone {p['zone']}, hours {p['start']} to {p['end']}, days {days_str}.")
        lines.append("What is the earliest start time?")
        return "\n".join(lines)

    else:
        lines = [
            f"Schedule a {duration}-minute meeting on {date}. The first participant, {organizer['name']}, is the organizer and is in {organizer['zone']}.",
            "All participants:"
        ]
        for p in participants:
            days_str = ", ".join(p['days'])
            lines.append(f"{p['name']} in {p['zone']} works {p['start']}-{p['end']} on {days_str}.")
        lines.append("Find the earliest meeting time.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

def generate(n: int, seed: int) -> list[dict]:
    """Return exactly n items, each with prompt, problem, and answer."""
    rng = random.Random(seed)
    items = []
    seen = set()
    no_slot_count = 0

    # Target counts
    n_dst = int(n * 0.40)
    n_no_slot_target = int(n * 0.10)  # 10% no-slot items
    n_no_slot_max = int(n * 0.25)
    n_no_slot_min = int(n * 0.05)

    # 1. Generate forced no-slot items (guaranteed no-slot)
    for _ in range(n_no_slot_target):
        while True:
            problem = _generate_forced_no_slot(rng)
            sig = _problem_signature(problem)
            if sig not in seen:
                break
        ans = compute_answer(problem)
        # It should be no-slot, but just in case, we still count it if it is.
        if ans['start_utc'] is None:
            no_slot_count += 1
        seen.add(sig)
        prompt = _make_prompt(problem, rng)
        items.append({"prompt": prompt, "problem": problem, "answer": ans})

    # 2. Generate DST-near items, trying to make them have a slot.
    for _ in range(n_dst):
        while True:
            problem, ans = _generate_dst_near_with_slot(rng)
            sig = _problem_signature(problem)
            if sig not in seen:
                break
        if ans['start_utc'] is None:
            no_slot_count += 1
        seen.add(sig)
        prompt = _make_prompt(problem, rng)
        items.append({"prompt": prompt, "problem": problem, "answer": ans})

    # 3. Fill the rest with random items, but keep no-slot rate under control.
    while len(items) < n:
        # If we are already above the maximum no-slot, generate guaranteed-slot items.
        if no_slot_count >= n_no_slot_max:
            problem = _generate_guaranteed_slot(rng)
            sig = _problem_signature(problem)
            if sig in seen:
                continue
            ans = compute_answer(problem)
            # Guaranteed slot, but just in case.
            if ans['start_utc'] is None:
                no_slot_count += 1
            seen.add(sig)
            prompt = _make_prompt(problem, rng)
            items.append({"prompt": prompt, "problem": problem, "answer": ans})
            continue

        # Otherwise generate random items.
        problem = _generate_random(rng)
        sig = _problem_signature(problem)
        if sig in seen:
            continue
        ans = compute_answer(problem)
        if ans['start_utc'] is None:
            # Only accept no-slot random items if we are below the max.
            if no_slot_count >= n_no_slot_max:
                continue
            no_slot_count += 1
        seen.add(sig)
        prompt = _make_prompt(problem, rng)
        items.append({"prompt": prompt, "problem": problem, "answer": ans})

    # Final sanity: ensure no-slot rate is within [5%, 25%].
    # (It should be by construction, but we can adjust if needed by replacing
    # some items. This is rarely triggered.)
    current_rate = no_slot_count / n
    if current_rate < n_no_slot_min / n:
        # Need more no-slot items: replace some guaranteed-slot items with forced no-slot.
        # Find indices of guaranteed-slot items (they are at the end, but we can search).
        indices_to_replace = []
        for i, item in enumerate(items):
            if item['answer']['start_utc'] is not None:
                indices_to_replace.append(i)
                if len(indices_to_replace) >= (n_no_slot_min - no_slot_count):
                    break
        for idx in indices_to_replace:
            while True:
                problem = _generate_forced_no_slot(rng)
                sig = _problem_signature(problem)
                if sig not in seen:
                    break
            ans = compute_answer(problem)
            if ans['start_utc'] is None:
                no_slot_count += 1
            seen.add(sig)
            prompt = _make_prompt(problem, rng)
            items[idx] = {"prompt": prompt, "problem": problem, "answer": ans}
    elif current_rate > n_no_slot_max / n:
        # Need fewer no-slot items: replace some no-slot items with guaranteed-slot.
        indices_to_replace = []
        for i, item in enumerate(items):
            if item['answer']['start_utc'] is None:
                indices_to_replace.append(i)
                if len(indices_to_replace) >= (no_slot_count - n_no_slot_max):
                    break
        for idx in indices_to_replace:
            while True:
                problem = _generate_guaranteed_slot(rng)
                sig = _problem_signature(problem)
                if sig not in seen:
                    break
            ans = compute_answer(problem)
            if ans['start_utc'] is None:
                no_slot_count += 1
            else:
                no_slot_count -= 1  # we replaced a no-slot with a slot
            seen.add(sig)
            prompt = _make_prompt(problem, rng)
            items[idx] = {"prompt": prompt, "problem": problem, "answer": ans}

    return items
```