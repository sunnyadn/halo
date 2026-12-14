"""Hand-computed DST cases for the skill-1 reference solver, plus a brute-force cross-check on random problems."""

import random
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

import reference as R


def P(day, dur, *parts):
    return {
        "date": day,
        "duration_min": dur,
        "participants": [
            {"name": f"P{i}", "zone": z, "start": s, "end": e, "days": d} for i, (z, s, e, d) in enumerate(parts)
        ],
    }


ALL = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WK = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def ans(start, *locs):
    return {"start_utc": start, "local_starts": list(locs)}


NONE = {"start_utc": None, "local_starts": None}

CASES = {
    # New York spring-forward (02:00 -> 03:00): wall 01:00-04:00 holds only 2 real hours.
    "ny_gap_fits": (
        P("2026-03-08", 120, ("America/New_York", "01:00", "04:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        ans("2026-03-08T06:00Z", "2026-03-08T01:00-05:00", "2026-03-08T06:00+00:00"),
    ),
    "ny_gap_too_long": (
        P("2026-03-08", 135, ("America/New_York", "01:00", "04:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        NONE,
    ),
    # New York fall-back (02:00 -> 01:00): 01:00-01:30 happens twice; earliest occurrence is EDT.
    "ny_overlap_first": (
        P("2026-11-01", 30, ("America/New_York", "01:00", "01:30", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        ans("2026-11-01T05:00Z", "2026-11-01T01:00-04:00", "2026-11-01T05:00+00:00"),
    ),
    "ny_overlap_second": (
        P("2026-11-01", 30, ("America/New_York", "01:00", "01:30", ["Sun"]), ("UTC", "05:45", "23:45", ALL)),
        ans("2026-11-01T06:00Z", "2026-11-01T01:00-05:00", "2026-11-01T06:00+00:00"),
    ),
    # Wall 00:00-03:00 on fall-back day is 4 real hours, so a 3-hour meeting fits from midnight.
    "ny_overlap_long_day": (
        P("2026-11-01", 180, ("America/New_York", "00:00", "03:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        ans("2026-11-01T04:00Z", "2026-11-01T00:00-04:00", "2026-11-01T04:00+00:00"),
    ),
    # Organizer's 25-hour day: the window reaches 04:30Z the next UTC day.
    "ny_25h_window": (
        P("2026-11-01", 15, ("America/New_York", "00:00", "23:45", ALL), ("Asia/Tokyo", "13:30", "13:45", ["Mon"])),
        ans("2026-11-02T04:30Z", "2026-11-01T23:30-05:00", "2026-11-02T13:30+09:00"),
    ),
    # Organizer's 23-hour day: 04:00Z on Mar 9 is already Mar 9 in New York.
    "ny_23h_window": (
        P("2026-03-08", 15, ("America/New_York", "00:00", "23:45", ALL), ("Asia/Tokyo", "13:00", "13:15", ["Mon"])),
        NONE,
    ),
    # Lord Howe 30-minute DST jump 02:00 -> 02:30.
    "lord_howe_gap": (
        P("2026-10-04", 30, ("Australia/Lord_Howe", "02:00", "03:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        ans("2026-10-03T15:30Z", "2026-10-04T02:30+11:00", "2026-10-03T15:30+00:00"),
    ),
    "lord_howe_gap_too_long": (
        P("2026-10-04", 45, ("Australia/Lord_Howe", "02:00", "03:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        NONE,
    ),
    # +05:45 against London summer time.
    "kathmandu_london": (
        P("2026-06-15", 60, ("Asia/Kathmandu", "09:00", "17:00", WK), ("Europe/London", "09:00", "17:00", WK)),
        ans("2026-06-15T08:00Z", "2026-06-15T13:45+05:45", "2026-06-15T09:00+01:00"),
    ),
    # Date line: Auckland Monday morning is Honolulu Sunday.
    "dateline_weekday_none": (
        P("2026-06-15", 30, ("Pacific/Auckland", "09:00", "17:00", WK), ("Pacific/Honolulu", "09:00", "17:00", WK)),
        NONE,
    ),
    "dateline_weekday_sunday": (
        P("2026-06-15", 30, ("Pacific/Auckland", "09:00", "17:00", WK), ("Pacific/Honolulu", "09:00", "17:00", ALL)),
        ans("2026-06-14T21:00Z", "2026-06-15T09:00+12:00", "2026-06-14T11:00-10:00"),
    ),
    # Havana springs forward at midnight: the organizer's day starts at 01:00.
    "havana_midnight_gap": (
        P("2026-03-08", 60, ("America/Havana", "00:00", "02:00", ["Sun"]), ("UTC", "00:00", "23:45", ALL)),
        ans("2026-03-08T05:00Z", "2026-03-08T01:00-04:00", "2026-03-08T05:00+00:00"),
    ),
    # Santiago falls back at 24:00 Saturday: Saturday 23:00-24:00 happens twice.
    "santiago_overlap": (
        P("2026-04-04", 45, ("America/Santiago", "23:00", "23:45", ["Sat"]), ("UTC", "03:00", "23:45", ["Sun"])),
        ans("2026-04-05T03:00Z", "2026-04-04T23:00-04:00", "2026-04-05T03:00+00:00"),
    ),
    # Chatham +13:45 in southern summer.
    "chatham": (
        P("2026-01-15", 15, ("Pacific/Chatham", "09:00", "10:00", ["Thu"]), ("UTC", "20:00", "21:00", ["Wed"])),
        ans("2026-01-14T20:00Z", "2026-01-15T09:45+13:45", "2026-01-14T20:00+00:00"),
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_hand_cases(name):
    problem, expected = CASES[name]
    assert R.solve(problem) == expected


# ---------------------------------------------------------------------------------------------------------------
# Brute force straight from the spec wording: minute by minute, no interval arithmetic.
# ---------------------------------------------------------------------------------------------------------------


def brute(problem):
    d = date.fromisoformat(problem["date"])
    org = ZoneInfo(problem["participants"][0]["zone"])
    zs = [(ZoneInfo(p["zone"]), R._minutes(p["start"]), R._minutes(p["end"]), set(p["days"])) for p in problem["participants"]]

    def ok(t):
        if t.astimezone(org).date() != d:
            return False
        for tz, s, e, days in zs:
            lt = t.astimezone(tz)
            if R.WEEKDAYS[lt.weekday()] not in days or not s <= lt.hour * 60 + lt.minute < e:
                return False
        return True

    t = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) - timedelta(hours=15)
    end = t + timedelta(hours=56)
    dur = problem["duration_min"]
    while t < end:
        if all(ok(t + timedelta(minutes=k)) for k in range(dur)):
            return {
                "start_utc": f"{t:%Y-%m-%dT%H:%M}Z",
                "local_starts": [R._fmt_local(R._to_min(t), p["zone"]) for p in problem["participants"]],
            }
        t += timedelta(minutes=15)
    return NONE


def _transition_dates():
    """Dates within a day of an offset change in some whitelist zone, so random problems hit DST often."""
    out = set()
    for z in R.ALLOWED_ZONES:
        segs = R._constant_offset_segments(ZoneInfo(z), R._to_min(datetime(2025, 1, 1, tzinfo=timezone.utc)),
                                           R._to_min(datetime(2027, 12, 31, tzinfo=timezone.utc)))
        for a, _, _ in segs[1:]:
            day = R._from_min(a).date()
            out.update({day - timedelta(days=1), day, day + timedelta(days=1)})
    return sorted(x for x in out if R.DATE_MIN <= x <= R.DATE_MAX)


def random_problem(rng, dates):
    n = rng.randint(2, 4)
    parts = []
    for i in range(n):
        if rng.random() < 0.5:  # wide windows so many problems have a slot
            s = rng.randrange(0, 12 * 4) * 15
            e = rng.randrange(max(s // 15 + 1, 60), 96) * 15
            days = rng.sample(R.WEEKDAYS, rng.randint(5, 7))
        else:  # narrow windows that sit on transition hours
            s = rng.randrange(0, 22 * 4) * 15
            e = rng.randrange(s // 15 + 1, min(s // 15 + 16, 96)) * 15
            days = rng.sample(R.WEEKDAYS, rng.randint(1, 7))
        parts.append({"name": f"N{i}", "zone": rng.choice(R.ALLOWED_ZONES),
                      "start": f"{s // 60:02d}:{s % 60:02d}", "end": f"{e // 60:02d}:{e % 60:02d}", "days": days})
    return {"date": rng.choice(dates).isoformat(), "duration_min": rng.choice([15, 30, 45, 60, 90]),
            "participants": parts}


def test_matches_brute_force_on_random_dst_heavy_problems():
    rng = random.Random(7)
    dates = _transition_dates()
    found = 0
    for _ in range(1500):
        p = random_problem(rng, dates)
        got = R.solve(p)
        assert got == brute(p), p
        found += got["start_utc"] is not None
    assert found > 150  # the random problems are not all trivially empty


def test_normalize_answer_formats_and_offsets():
    gold = ans("2026-03-08T06:00Z", "2026-03-08T01:00-05:00")
    same = ans("2026-03-08T06:00:00+00:00", "2026-03-08T01:00:00-05:00")
    wrong_offset = ans("2026-03-08T06:00Z", "2026-03-08T02:00-04:00")  # same instant, wrong stated offset
    assert R.normalize_answer(gold) == R.normalize_answer(same)
    assert R.normalize_answer(gold) != R.normalize_answer(wrong_offset)
    assert R.normalize_answer(NONE) == R.normalize_answer({"start_utc": None, "local_starts": []})
    with pytest.raises(ValueError):
        R.normalize_answer(ans("2026-03-08T06:00", "2026-03-08T01:00-05:00"))  # naive start


@pytest.mark.parametrize("bad", [
    {"date": "2024-12-31"},
    {"duration_min": 20},
    {"participants": [{"name": "A", "zone": "US/Eastern", "start": "09:00", "end": "17:00", "days": ["Mon"]}] * 2},
])
def test_validate_rejects(bad):
    p = {**CASES["kathmandu_london"][0], **bad}
    with pytest.raises(ValueError):
        R.validate_problem(p)


def test_whitelist_zones_load_from_pinned_tzdata():
    for z in R.ALLOWED_ZONES:
        ZoneInfo(z)


def test_spec_quotes_the_exact_format_instruction():
    spec = (Path(__file__).resolve().parents[1] / "spec_tz.md").read_text()
    quoted = " ".join(line[4:] for line in spec.splitlines() if line.startswith("  > "))
    assert " ".join(R.FORMAT_INSTRUCTION.split()) == " ".join(quoted.split())
