```python
# Availability is evaluated on UTC 15-minute blocks; all relevant boundaries
# lie on that grid. DST transition dates are discovered with zoneinfo, and
# focused items are accepted only when a transition is within 24 hours of the
# organizer's search window.

import json
import random
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

_UTC = timezone.utc
_STEP = timedelta(minutes=15)
_DAY_CODES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_FULL_DAYS = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
)

_ZONES = (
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
    "Australia/Lord_Howe",
    "Pacific/Auckland", "Pacific/Chatham", "Pacific/Honolulu",
    "Pacific/Kiritimati", "Pacific/Pago_Pago",
    "America/St_Johns", "America/Halifax", "America/New_York",
    "America/Toronto", "America/Chicago", "America/Denver", "America/Phoenix",
    "America/Los_Angeles", "America/Anchorage", "America/Mexico_City",
    "America/Havana", "America/Bogota", "America/Sao_Paulo",
    "America/Argentina/Buenos_Aires", "America/Santiago",
)

_DURATIONS = (30, 60, 45, 90, 120, 15, 180, 75, 240, 60, 105, 150)

_NAMES = (
    "Ana", "Ravi", "Bo", "Mei", "Luca", "Sofia", "Mateo", "Priya",
    "Noah", "Aisha", "Kenji", "Elena", "Omar", "Ingrid", "Diego",
    "Freya", "Kofi", "Zara", "Hugo", "Leila", "Marcus", "Nadia",
    "Felix", "Clara", "Jamal", "Ines", "Theo", "Hana", "Viktor",
    "Mira", "Arjun", "Sven", "Tessa", "Idris", "Lucia", "Pavel",
    "Renata", "Caleb", "Amara", "Dalia", "Soren", "Yuki", "Elif",
    "Tomas", "Greta", "Niko", "Farah", "Selim", "Petra", "Andre",
    "Camila", "Rhea", "Dario", "Emil", "Saskia", "Kiran", "Alina",
    "Marek", "Noor", "Tariq", "Lena", "Oscar", "Yasmin", "Milo",
    "Aya", "Raul",
)

_REGIONS = {}
for _zone_name in _ZONES:
    _REGIONS.setdefault(_zone_name.split("/")[0], []).append(_zone_name)


@lru_cache(maxsize=None)
def _zone(name):
    return ZoneInfo(name)


@lru_cache(maxsize=None)
def _search_window(zone_name, date_text):
    """Return the UTC half-open search window, aligned to the 15-minute grid."""
    target = date.fromisoformat(date_text)
    z = _zone(zone_name)
    base = datetime(target.year, target.month, target.day, tzinfo=_UTC)
    cursor = base - timedelta(days=1)
    stop = base + timedelta(days=2)
    first = None
    last = None
    while cursor < stop:
        if cursor.astimezone(z).date() == target:
            if first is None:
                first = cursor
            last = cursor
        cursor += _STEP
    if first is None:
        raise ValueError("The local calendar date does not occur")
    return first, last + _STEP


def _availability_mask(participant, window_start, block_count):
    z = _zone(participant["zone"])
    allowed_days = set(participant["days"])
    start_min = int(participant["start"][:2]) * 60 + int(participant["start"][3:])
    end_min = int(participant["end"][:2]) * 60 + int(participant["end"][3:])
    mask = 0
    cursor = window_start
    for index in range(block_count):
        local = cursor.astimezone(z)
        wall_min = local.hour * 60 + local.minute
        if (
            _DAY_CODES[local.weekday()] in allowed_days
            and start_min <= wall_min < end_min
        ):
            mask |= 1 << index
        cursor += _STEP
    return mask


def _solve(problem):
    participants = problem["participants"]
    window_start, window_end = _search_window(
        participants[0]["zone"], problem["date"]
    )
    block_count = int((window_end - window_start).total_seconds() // 900)
    needed = problem["duration_min"] // 15
    if needed > block_count:
        return {"start_utc": None, "local_starts": None}

    common = (1 << block_count) - 1
    for participant in participants:
        common &= _availability_mask(participant, window_start, block_count)
        if not common:
            return {"start_utc": None, "local_starts": None}

    width = (1 << needed) - 1
    for index in range(block_count - needed + 1):
        if ((common >> index) & width) == width:
            start = window_start + timedelta(minutes=15 * index)
            local_starts = [
                start.astimezone(_zone(p["zone"])).isoformat(timespec="minutes")
                for p in participants
            ]
            return {
                "start_utc": start.strftime("%Y-%m-%dT%H:%MZ"),
                "local_starts": local_starts,
            }
    return {"start_utc": None, "local_starts": None}


_GRID_EPOCH = datetime(1970, 1, 1, tzinfo=_UTC)


def _grid_number(value):
    delta = value - _GRID_EPOCH
    return (delta.days * 86400 + delta.seconds) // 900


def _grid_time(value):
    return _GRID_EPOCH + timedelta(minutes=15 * value)


@lru_cache(maxsize=1)
def _dst_setups():
    """Find offset changes and nearby valid organizer dates without date tables."""
    scan_start = datetime(2024, 11, 1, tzinfo=_UTC)
    scan_end = datetime(2028, 2, 1, tzinfo=_UTC)
    start_index = _grid_number(scan_start)
    end_index = _grid_number(scan_end)
    events = []

    # Six-hour scans locate every change; a grid binary search finds its instant.
    for zone_name in _ZONES:
        z = _zone(zone_name)
        previous_index = start_index
        previous_offset = _grid_time(previous_index).astimezone(z).utcoffset()
        index = start_index + 24
        while index <= end_index:
            current_offset = _grid_time(index).astimezone(z).utcoffset()
            if current_offset != previous_offset:
                low = previous_index
                high = index
                old_offset = previous_offset
                while high - low > 1:
                    middle = (low + high) // 2
                    middle_offset = _grid_time(middle).astimezone(z).utcoffset()
                    if middle_offset == old_offset:
                        low = middle
                    else:
                        high = middle
                events.append((zone_name, _grid_time(high)))
            previous_index = index
            previous_offset = current_offset
            index += 24

    setups = {2025: [], 2026: [], 2027: []}
    for zone_name, transition in events:
        z = _zone(zone_name)
        transition_date = transition.astimezone(z).date()
        for delta_days in (-1, 0, 1):
            setup_date = transition_date + timedelta(days=delta_days)
            if setup_date.year not in setups:
                continue
            date_text = setup_date.isoformat()
            window_start, window_end = _search_window(zone_name, date_text)
            if transition < window_start:
                distance = window_start - transition
            elif transition >= window_end:
                distance = transition - window_end
            else:
                distance = timedelta(0)
            if distance <= timedelta(hours=24):
                setups[setup_date.year].append((zone_name, date_text, transition))
    return setups


def _pick_names(rng, count):
    pool = list(_NAMES)
    rng.shuffle(pool)
    chosen = []
    for candidate in pool:
        folded = candidate.lower()
        if all(
            folded not in other.lower() and other.lower() not in folded
            for other in chosen
        ):
            chosen.append(candidate)
            if len(chosen) == count:
                return chosen
    raise RuntimeError("Insufficient compatible names")


def _random_date(rng, year):
    first = date(year, 1, 1)
    days = (date(year + 1, 1, 1) - first).days
    return (first + timedelta(days=rng.randrange(days))).isoformat()


def _choose_zones(rng, organizer, required, count, simple):
    if simple:
        return [organizer] * count
    result = [organizer]
    if required != organizer:
        result.append(required)
    regional = _REGIONS[organizer.split("/")[0]]
    while len(result) < count:
        roll = rng.random()
        if roll < 0.18:
            choice = organizer
        elif roll < 0.58:
            choice = rng.choice(regional)
        else:
            choice = rng.choice(_ZONES)
        result.append(choice)
    return result


def _meeting_requirement(start, blocks, zone_name):
    """Wall-clock bounds that certainly cover every block of a real meeting."""
    z = _zone(zone_name)
    local_day = None
    earliest = 1440
    latest = -1
    for block in range(blocks):
        local = (start + timedelta(minutes=15 * block)).astimezone(z)
        if local_day is None:
            local_day = local.date()
        elif local.date() != local_day:
            return None
        wall_min = local.hour * 60 + local.minute
        earliest = min(earliest, wall_min)
        latest = max(latest, wall_min)
    required_end = latest + 15
    if required_end > 23 * 60 + 45:
        return None
    return local_day.weekday(), earliest, required_end


def _choose_days(rng, required):
    roll = rng.random()
    if roll < 0.38:
        selected = {required}
        for weekday in range(7):
            if rng.random() < 0.22:
                selected.add(weekday)
    elif roll < 0.58:
        selected = set(range(7))
    elif roll < 0.82 and required < 5:
        selected = set(range(5))
    elif roll < 0.92 and required < 6:
        selected = set(range(6))
    else:
        selected = {required}
    selected.add(required)
    return [_DAY_CODES[i] for i in range(7) if i in selected]


def _format_minutes(value):
    return f"{value // 60:02d}:{value % 60:02d}"


def _make_calendar(rng, requirement, tight):
    required_weekday, required_start, required_end = requirement
    span = required_end - required_start
    if tight or rng.random() < 0.25:
        extra = rng.choice((0, 0, 15, 30, 45, 60, 90))
    else:
        desired = rng.choice((360, 420, 480, 480, 540, 600))
        extra = max(0, desired - span)

    lead = 15 * rng.randrange(extra // 15 + 1)
    trail = extra - lead
    lead = min(lead, required_start)
    trail = min(trail, 23 * 60 + 45 - required_end)
    start = required_start - lead
    end = required_end + trail
    return _format_minutes(start), _format_minutes(end), _choose_days(
        rng, required_weekday
    )


def _build_feasible(rng, date_text, duration, names, zones, transition, hard):
    """Construct around a real instant, then independently solve the result."""
    organizer_zone = zones[0]
    window_start, window_end = _search_window(organizer_zone, date_text)
    total_blocks = int((window_end - window_start).total_seconds() // 900)
    needed = duration // 15
    if needed > total_blocks:
        return None

    indices = list(range(total_blocks - needed + 1))
    rng.shuffle(indices)

    if transition is not None and rng.random() < 0.85:
        transition_block = int((transition - window_start).total_seconds() // 900)
        center = (
            transition_block
            - rng.randrange(needed + 1)
            + rng.randint(-2, 2)
        )
        indices.sort(key=lambda value: abs(value - center))
    elif rng.random() < 0.80:
        preferred = []
        remainder = []
        organizer_tz = _zone(organizer_zone)
        for index in indices:
            local = (window_start + timedelta(minutes=15 * index)).astimezone(
                organizer_tz
            )
            wall_min = local.hour * 60 + local.minute
            if 6 * 60 <= wall_min <= 19 * 60:
                preferred.append(index)
            else:
                remainder.append(index)
        indices = preferred + remainder

    for index in indices[:48]:
        start = window_start + timedelta(minutes=15 * index)
        participants = []
        for name, zone_name in zip(names, zones):
            requirement = _meeting_requirement(start, needed, zone_name)
            if requirement is None:
                break
            work_start, work_end, days = _make_calendar(rng, requirement, hard)
            participants.append({
                "name": name,
                "zone": zone_name,
                "start": work_start,
                "end": work_end,
                "days": days,
            })
        else:
            return {
                "date": date_text,
                "duration_min": duration,
                "participants": participants,
            }
    return None


def _force_disjoint(problem):
    first, second = problem["participants"][:2]
    second["zone"] = first["zone"]
    first["start"] = "00:00"
    first["end"] = "08:00"
    second["start"] = "08:00"
    second["end"] = "16:00"
    first["days"] = list(_DAY_CODES)
    second["days"] = list(_DAY_CODES)


def _sabotage(problem, rng):
    """Turn a feasible problem into one of several verifiably impossible ones."""
    first, second = problem["participants"][:2]
    style = rng.randrange(3)

    if style == 0:
        second["zone"] = first["zone"]
        cut = rng.choice(("06:00", "08:00", "12:00", "16:00"))
        first["start"] = "00:00"
        first["end"] = cut
        second["start"] = cut
        second["end"] = "23:45"
        first["days"] = list(_DAY_CODES)
        second["days"] = list(_DAY_CODES)
    elif style == 1:
        # Exclude every weekday that the second participant's local dates can
        # have during the search window. This also exercises date-line cases.
        window_start, window_end = _search_window(first["zone"], problem["date"])
        second_tz = _zone(second["zone"])
        present = set()
        cursor = window_start
        while cursor < window_end:
            present.add(cursor.astimezone(second_tz).weekday())
            cursor += _STEP
        missing = [weekday for weekday in range(7) if weekday not in present]
        if not missing:
            _force_disjoint(problem)
        else:
            second["days"] = [_DAY_CODES[rng.choice(missing)]]
    else:
        # Their common wall-clock interval is only 15 minutes, shorter than
        # the requested meeting even if a clock change repeats part of it.
        second["zone"] = first["zone"]
        first["start"] = "08:00"
        first["end"] = "12:00"
        second["start"] = "11:45"
        second["end"] = "16:00"
        first["days"] = list(_DAY_CODES)
        second["days"] = list(_DAY_CODES)
        problem["duration_min"] = max(45, problem["duration_min"])


def _days_text(days):
    return ", ".join(_FULL_DAYS[_DAY_CODES.index(day)] for day in days)


def _make_prompt(problem, rng):
    participants = problem["participants"]
    organizer = participants[0]
    date_text = problem["date"]
    duration = problem["duration_min"]
    weekday = date.fromisoformat(date_text).weekday()
    nice_date = f"{_FULL_DAYS[weekday]}, {date_text}"

    bullets = []
    numbered = []
    table_rows = []
    for index, participant in enumerate(participants):
        role = " (organizer)" if index == 0 else ""
        days = _days_text(participant["days"])
        bullets.append(
            f"- {participant['name']}{role}: time zone {participant['zone']}; "
            f"working hours {participant['start']} to {participant['end']}; "
            f"working days: {days}."
        )
        numbered.append(
            f"{index + 1}. {participant['name']}{role} — {participant['zone']}, "
            f"{participant['start']} to {participant['end']}, {days}."
        )
        table_rows.append(
            f"| {participant['name']}{role} | {participant['zone']} | "
            f"{participant['start']} to {participant['end']} | {days} |"
        )

    template = rng.randrange(4)
    if template == 0:
        return (
            f"Hi {organizer['name']},\n\n"
            f"Could you find the earliest start for a {duration}-minute meeting on "
            f"{nice_date}? You are the organizer, and that date is on your calendar "
            f"in {organizer['zone']}. The hours below are local to each person's "
            f"listed time zone.\n\n"
            + "\n".join(bullets)
            + "\n\nThanks for checking everyone's calendar."
        )
    if template == 1:
        return (
            "Meeting planning request\n\n"
            f"Date on the organizer's calendar: {date_text}\n"
            f"Meeting length: {duration} minutes\n"
            f"Organizer: {organizer['name']}, whose time zone is {organizer['zone']}\n\n"
            "Participant calendars, in order (all working hours are local):\n"
            + "\n".join(numbered)
            + "\n\nPlease identify when the whole group can first get together."
        )
    if template == 2:
        return (
            f"Could you help me plan a {duration}-minute call on {nice_date}? "
            f"{organizer['name']} is organizing it, so use that date on "
            f"{organizer['name']}'s calendar in {organizer['zone']}.\n\n"
            "Here are the calendars, with hours given in each listed time zone:\n"
            + "\n".join(bullets)
            + "\n\nWhat start time should we propose?"
        )
    return (
        f"Please arrange a {duration}-minute meeting on {date_text}. "
        f"{organizer['name']} is the organizer in {organizer['zone']}, and the "
        f"requested date is on {organizer['name']}'s calendar.\n\n"
        "| Participant | Time zone | Local working hours | Working days |\n"
        "|---|---|---|---|\n"
        + "\n".join(table_rows)
        + "\n\nPlease find the earliest suitable start for the group."
    )


def generate(n: int, seed: int) -> list[dict]:
    if n < 0:
        raise ValueError("n must be nonnegative")
    rng = random.Random(seed)

    # The initial coverage items guarantee every zone, all participant counts,
    # many durations, and all three years. Focus flags are assigned afterward.
    reserved = min(n, len(_ZONES))
    flag_pool = list(range(reserved, n))
    dst_flags = [False] * n
    no_slot_flags = [False] * n

    dst_count = min((2 * n) // 5, len(flag_pool))
    for index in rng.sample(flag_pool, dst_count):
        dst_flags[index] = True
    no_slot_count = min((3 * n) // 25, len(flag_pool))
    for index in rng.sample(flag_pool, no_slot_count):
        no_slot_flags[index] = True

    items = []
    seen = set()

    for index in range(n):
        year = 2025 + index % 3
        participant_count = 2 + index % 5
        duration = _DURATIONS[index % len(_DURATIONS)]
        required_zone = _ZONES[index % len(_ZONES)]
        attempt = 0

        while True:
            attempt += 1
            if dst_flags[index]:
                choices = _dst_setups()[year]
                preferred = [entry for entry in choices if entry[0] == required_zone]
                if preferred and rng.random() < 0.65:
                    choices = preferred
                organizer_zone, date_text, transition = rng.choice(choices)
            else:
                organizer_zone = required_zone
                date_text = _random_date(rng, year)
                transition = None

            names = _pick_names(rng, participant_count)
            zones = _choose_zones(
                rng,
                organizer_zone,
                required_zone,
                participant_count,
                simple=attempt > 25,
            )
            hard = dst_flags[index] and rng.random() < 0.70
            problem = _build_feasible(
                rng, date_text, duration, names, zones, transition, hard
            )
            if problem is None:
                continue

            if no_slot_flags[index]:
                _sabotage(problem, rng)

            answer = _solve(problem)
            if no_slot_flags[index] and answer["start_utc"] is not None:
                _force_disjoint(problem)
                answer = _solve(problem)

            is_no_slot = answer["start_utc"] is None
            if is_no_slot != no_slot_flags[index]:
                continue

            key = json.dumps(
                problem, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
            if key in seen:
                continue
            seen.add(key)
            prompt = _make_prompt(problem, rng)
            items.append({"prompt": prompt, "problem": problem, "answer": answer})
            break

    return items
```