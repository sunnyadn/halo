```python
# tz_meeting generator: answers come from a scan of the UTC 15-minute grid with zoneinfo local times; DST change
# instants used for hard cases are found from zoneinfo at run time. Families: office, organizer/participant near a
# change, tight gap/overlap durations, date-line weekdays; ~13% no-slot targets via resampling.
import json
import random
from bisect import bisect_left
from datetime import date as Date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

UTCZ = timezone.utc
Q = timedelta(minutes=15)

ZONES = (
    "UTC "
    "Europe/London Europe/Dublin Europe/Lisbon Europe/Paris Europe/Berlin Europe/Madrid Europe/Rome "
    "Europe/Amsterdam Europe/Athens Europe/Helsinki Europe/Kyiv Europe/Istanbul Europe/Moscow Atlantic/Azores "
    "Africa/Cairo Africa/Johannesburg Africa/Lagos Africa/Nairobi Asia/Jerusalem Asia/Tehran Asia/Dubai "
    "Asia/Karachi Asia/Kolkata Asia/Kathmandu Asia/Dhaka Asia/Bangkok Asia/Singapore Asia/Shanghai "
    "Asia/Hong_Kong Asia/Tokyo Asia/Seoul "
    "Australia/Perth Australia/Eucla Australia/Darwin Australia/Adelaide Australia/Brisbane Australia/Sydney "
    "Australia/Lord_Howe Pacific/Auckland Pacific/Chatham Pacific/Honolulu Pacific/Kiritimati Pacific/Pago_Pago "
    "America/St_Johns America/Halifax America/New_York America/Toronto America/Chicago America/Denver "
    "America/Phoenix America/Los_Angeles America/Anchorage America/Mexico_City America/Havana America/Bogota "
    "America/Sao_Paulo America/Argentina/Buenos_Aires America/Santiago"
).split()

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FULL = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

DATE_MIN = Date(2025, 1, 1)
DATE_MAX = Date(2027, 12, 31)

# Typical working weeks (index of first day, number of days).
WORKWEEK = {
    "Asia/Jerusalem": (6, 5),
    "Africa/Cairo": (6, 5),  
    "Asia/Dhaka": (6, 5),    
    "Asia/Tehran": (5, 5),   
    "Asia/Kathmandu": (6, 6),
}

FAR_EAST = ["Pacific/Auckland", "Pacific/Chatham", "Pacific/Kiritimati", "Asia/Tokyo", "Asia/Seoul",
            "Australia/Sydney", "Australia/Lord_Howe", "Australia/Brisbane", "Asia/Shanghai", "Asia/Singapore"]
FAR_WEST = ["Pacific/Honolulu", "Pacific/Pago_Pago", "America/Anchorage", "America/Los_Angeles",
            "America/Denver", "America/Phoenix", "America/Chicago", "America/New_York", "America/Mexico_City",
            "America/Santiago"]

NAME_POOL = [
    "Ana", "Ravi", "Bo", "Mei", "Lukas", "Sofia", "Kenji", "Amara", "Diego", "Ingrid", "Tariq", "Yuki",
    "Olga", "Mateo", "Priya", "Jonas", "Leila", "Haruto", "Chloe", "Emeka", "Freya", "Omar", "Valentina",
    "Siddharth", "Hana", "Pierre", "Zanele", "Arjun", "Margot", "Dmitri", "Ngozi", "Felipe", "Aiko", "Bruno",
    "Camila", "Daniel", "Elif", "Farah", "Gustavo", "Hiroshi", "Isabel", "Jakub", "Kavya", "Lars", "Maya",
    "Nikolai", "Oren", "Paulo", "Quinn", "Rosa", "Sven", "Tomas", "Uma", "Viktor", "Wanjiru", "Ximena",
    "Yara", "Zoltan", "Aisha", "Bjorn", "Carmen", "Dara", "Eitan", "Fatima", "Giulia", "Hamid", "Ines",
    "Jae", "Kofi", "Lucia", "Mohammed", "Noa", "Oluwaseun", "Pooja", "Rafael", "Sakura", "Thabo", "Ulla",
    "Vera", "Wei", "Yusuf", "Zara", "Alejandro", "Bianca", "Ciaran", "Dewi", "Eduardo", "Fiona", "Goran",
    "Helga", "Ivan", "Jun", "Kai", "Lena", "Malik", "Nadia", "Orla", "Pedro", "Rania", "Sanjay", "Tuan",
    "Valeria", "Wiremu", "Yosef", "Zeynep", "Aroha", "Bilal", "Chen", "Dalia", "Eamon", "Gabriel", "Hyun",
    "Imani", "Joao", "Kiri", "Laszlo", "Mirela", "Nkechi", "Oskar", "Paola", "Rashid", "Selin", "Tane",
    "Vikram", "Wen", "Yerlan", "Zhanna", "Akosua", "Beatriz", "Cyrus", "Dorota", "Ewa", "Gideon", "Hoang",
    "Ilse", "Jamal", "Keiko", "Leilani", "Manon", "Nasrin", "Otieno", "Pita", "Rohan", "Saoirse", "Teodor",
    "Ulani", "Vusi", "Xiadani", "Yolanda", "Zeke",
]
_ABBREV = ["EST", "EDT", "CST", "CDT", "MST", "MDT", "PST", "PDT", "AKST", "AKDT", "HST", "GMT", "BST", "IST",
           "CET", "CEST", "EET", "EEST", "WET", "WEST", "MSK", "JST", "KST", "AEST", "AEDT", "ACST", "ACDT",
           "AWST", "NZST", "NZDT", "SAST", "WAT", "EAT", "CAT", "PKT", "NPT", "ICT", "SGT", "HKT", "ART", "BRT",
           "CLT", "CLST", "COT", "AST", "ADT", "NST", "NDT", "UTC", "DST", "IRST", "LHST", "CHAST", "SST", "WIB"]
NAMES = [nm for nm in NAME_POOL
         if not any(a.lower() in nm.lower() for a in _ABBREV) and not any(nm.lower() in z.lower() for z in ZONES)]

TOPICS = ["project sync", "design review", "planning call", "budget check-in", "incident retro",
          "quarterly review", "vendor call", "sprint planning", "hiring debrief", "kickoff meeting",
          "customer escalation call", "release go/no-go", "roadmap discussion", "contract review",
          "research sync", "board prep session", "onboarding session", "data review", "workshop",
          "status meeting"]

_ZI = {}


def zi(name):
    z = _ZI.get(name)
    if z is None:
        z = ZoneInfo(name)
        _ZI[name] = z
    return z


def hm(m):
    return "%02d:%02d" % (m // 60, m % 60)


def parse_hm(s):
    return int(s[:2]) * 60 + int(s[3:])


def fmt_offset(td):
    s = int(td.total_seconds())
    sign = "+" if s >= 0 else "-"
    s = abs(s)
    return "%s%02d:%02d" % (sign, s // 3600, (s % 3600) // 60)


def wall_min(dt):
    return dt.hour * 60 + dt.minute


# ---------------------------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------------------------

def window_grid(d, org_zone):
    """UTC grid instants g (15-min) whose organizer-local date is d, in order."""
    z = zi(org_zone)
    base = datetime(d.year, d.month, d.day, tzinfo=UTCZ) - timedelta(hours=18)
    out = []
    for i in range(60 * 4):
        g = base + i * Q
        if g.astimezone(z).date() == d:
            out.append(g)
    return out


def avail_mask(p, grid):
    z = zi(p["zone"])
    s = parse_hm(p["start"])
    e = parse_hm(p["end"])
    days = set(DAYS.index(x) for x in p["days"])
    res = []
    for g in grid:
        lo = g.astimezone(z)
        w = lo.hour * 60 + lo.minute
        res.append(lo.weekday() in days and s <= w < e)
    return res


def solve(problem):
    """Return (answer, grid) ; answer per spec section 4."""
    d = Date.fromisoformat(problem["date"])
    parts = problem["participants"]
    grid = window_grid(d, parts[0]["zone"])
    k = problem["duration_min"] // 15
    ok = [True] * len(grid)
    for p in parts:
        m = avail_mask(p, grid)
        ok = [a and b for a, b in zip(ok, m)]
    # grid cells must also be contiguous in time (window could in principle be non-contiguous)
    run = 0
    found = None
    for i in range(len(grid)):
        if ok[i] and (run == 0 or grid[i] - grid[i - 1] == Q):
            run += 1
        elif ok[i]:
            run = 1
        else:
            run = 0
        if run >= k:
            found = grid[i - k + 1]
            break
    if found is None:
        return {"start_utc": None, "local_starts": None}, grid
    locs = []
    for p in parts:
        lo = found.astimezone(zi(p["zone"]))
        locs.append(lo.strftime("%Y-%m-%dT%H:%M") + fmt_offset(lo.utcoffset()))
    return {"start_utc": found.strftime("%Y-%m-%dT%H:%MZ"), "local_starts": locs}, grid


# ---------------------------------------------------------------------------------------------------------
# DST transitions (found from zoneinfo at run time)
# ---------------------------------------------------------------------------------------------------------

_TRANS = {}


def _offset(z, t):
    return t.astimezone(z).utcoffset()


def transitions(zone):
    tr = _TRANS.get(zone)
    if tr is not None:
        return tr
    z = zi(zone)
    t = datetime(2024, 12, 20, tzinfo=UTCZ)
    end = datetime(2028, 1, 12, tzinfo=UTCZ)
    step = timedelta(hours=6)
    out = []
    prev = _offset(z, t)
    while t < end:
        n = t + step
        o = _offset(z, n)
        if o != prev:
            lo, hi = t, n  # offset(lo)==prev, offset(hi)!=prev
            while hi - lo > timedelta(minutes=1):
                mid = lo + (hi - lo) / 2
                mid = mid.replace(second=0, microsecond=0)
                if mid <= lo:
                    mid = lo + timedelta(minutes=1)
                if _offset(z, mid) == prev:
                    lo = mid
                else:
                    hi = mid
            out.append(hi)
            prev = o
        t = n
    _TRANS[zone] = out
    return out


def dst_zones():
    return [z for z in ZONES if usable_transitions(z)]


def near_change(problem, grid):
    if not grid:
        return False
    w0 = grid[0] - timedelta(hours=24)
    w1 = grid[-1] + Q + timedelta(hours=24)
    for p in problem["participants"]:
        tr = transitions(p["zone"])
        i = bisect_left(tr, w0)
        if i < len(tr) and tr[i] <= w1:
            return True
    return False


# ---------------------------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------------------------

def pick_names(rng, k):
    chosen = []
    pool = NAMES[:]
    rng.shuffle(pool)
    for nm in pool:
        low = nm.lower()
        if any(low in c.lower() or c.lower() in low for c in chosen):
            continue
        chosen.append(nm)
        if len(chosen) == k:
            break
    return chosen


def q(m):
    return (m // 15) * 15


def clamp_hours(s, e):
    s = max(0, min(s, 1410))
    e = max(15, min(e, 1425))
    s, e = q(s), q(e)
    if e <= s:
        if s + 15 <= 1425:
            e = s + 15
        else:
            s = e - 15
    return s, e


def regular_hours(rng):
    r = rng.random()
    if r < 0.55:
        s = rng.choice([420, 450, 480, 480, 480, 510, 540, 540, 540, 570, 600, 465, 495, 525])
        e = s + rng.choice([360, 420, 480, 480, 510, 540, 540, 600])
    elif r < 0.72:
        s = rng.choice([360, 390, 420, 450])
        e = rng.choice([1080, 1110, 1140, 1200, 1260, 1290])
    elif r < 0.82:
        s = rng.choice([720, 780, 840, 900, 1020, 1080, 1140, 1200])
        e = s + rng.choice([240, 300, 360, 420, 480])
    elif r < 0.90:
        s = rng.choice([0, 0, 60, 120, 180, 240, 300])
        e = s + rng.choice([240, 300, 360, 420, 480])
    elif r < 0.96:
        s = rng.choice([480, 540, 600, 780, 840])
        e = s + rng.choice([180, 240, 270])
    else:
        s, e = 0, 1425
    return clamp_hours(s, e)


def run_days(first, length):
    return [DAYS[(first + i) % 7] for i in range(length)]


def culture_days(rng, zone):
    r = rng.random()
    if r < 0.72:
        f, n = WORKWEEK.get(zone, (0, 5))
        return run_days(f, n)
    if r < 0.82:
        f, n = WORKWEEK.get(zone, (0, 5))
        return run_days(f, n + 1)
    if r < 0.88:
        return list(DAYS)
    if r < 0.93:
        return run_days(rng.randrange(7), rng.choice([3, 4, 5]))
    if r < 0.97:
        return sorted(rng.sample(DAYS, rng.choice([2, 3, 4])), key=DAYS.index)
    return rng.choice([["Sat", "Sun"], ["Sat"], ["Sun"], ["Fri", "Sat", "Sun"]])


def ensure_day(days, wd, rng, p=0.9):
    if DAYS[wd] in days or rng.random() >= p:
        return days
    out = list(days) + [DAYS[wd]]
    return sorted(out, key=DAYS.index)


def anchored_hours(rng, zone, anchor, dur):
    lo = anchor.astimezone(zi(zone))
    w = wall_min(lo)
    pad1 = rng.choice([0, 0, 15, 30, 60, 60, 90, 120, 180, 240, 300, -15, -30])
    pad2 = rng.choice([0, 0, 15, 30, 60, 120, 180, 240, 300, -15])
    s, e = clamp_hours(w - pad1, w + dur + pad2)
    return s, e, lo.weekday()


def make_participant(name, zone, s, e, days):
    return {"name": name, "zone": zone, "start": hm(s), "end": hm(e), "days": list(days)}


def pick_duration(rng):
    return rng.choice([15, 30, 30, 30, 45, 45, 60, 60, 60, 60, 75, 90, 90, 120, 120, 150, 180, 240])


def pick_count(rng):
    return rng.choices([2, 3, 4, 5, 6], weights=[28, 30, 20, 13, 9])[0]


def random_date(rng):
    span = (DATE_MAX - DATE_MIN).days
    return DATE_MIN + timedelta(days=rng.randrange(span + 1))


def random_zone(rng, exclude=()):
    while True:
        z = rng.choice(ZONES)
        if z not in exclude or rng.random() < 0.15:
            return z


def usable_transitions(zone):
    lo = datetime(2025, 1, 3, tzinfo=UTCZ)
    hi = datetime(2027, 12, 29, tzinfo=UTCZ)
    return [t for t in transitions(zone) if lo <= t <= hi]


def pick_transition(rng, zone):
    tr = usable_transitions(zone)
    return rng.choice(tr) if tr else None


def build_others(rng, problem_parts, names, zones, d, anchor, dur, p_anchor=0.7):
    for nm, zone in zip(names, zones):
        if anchor is not None and rng.random() < p_anchor:
            s, e, wd = anchored_hours(rng, zone, anchor, dur)
            days = ensure_day(culture_days(rng, zone), wd, rng, 0.92)
        else:
            s, e = regular_hours(rng)
            days = culture_days(rng, zone)
        problem_parts.append(make_participant(nm, zone, s, e, days))


def org_avail_cells(org, grid):
    m = avail_mask(org, grid)
    return [g for g, ok in zip(grid, m) if ok]


# ---------------------------------------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------------------------------------

def fam_office(rng, n):
    d = random_date(rng)
    names = pick_names(rng, n)
    zones = [random_zone(rng)]
    for _ in range(n - 1):
        zones.append(random_zone(rng, zones))
    dur = pick_duration(rng)
    s, e = regular_hours(rng)
    days = ensure_day(culture_days(rng, zones[0]), d.weekday(), rng, 0.9)
    org = make_participant(names[0], zones[0], s, e, days)
    grid = window_grid(d, zones[0])
    cells = org_avail_cells(org, grid)
    anchor = rng.choice(cells) if cells else (rng.choice(grid) if grid else None)
    parts = [org]
    build_others(rng, parts, names[1:], zones[1:], d, anchor, dur, 0.65)
    return {"date": d.isoformat(), "duration_min": dur, "participants": parts}


def _transition_walls(zone, T):
    """Return (after_date, lo, hi): wall-minute span (relative to after_date) touched by the change."""
    z = zi(zone)
    before = (T - Q).astimezone(z)
    after = T.astimezone(z)
    bend = wall_min(before) + 15 + (before.date() - after.date()).days * 1440
    aw = wall_min(after)
    return after.date(), min(bend, aw), max(bend, aw)


def fam_dst_org(rng, n):
    zone = rng.choice(DSTZ)
    T = pick_transition(rng, zone)
    if T is None:
        return None
    adate, lo, hi = _transition_walls(zone, T)
    delta = rng.choices([0, -1, 1], weights=[60, 20, 20])[0]
    d = adate + timedelta(days=delta)
    names = pick_names(rng, n)
    zones = [zone]
    for _ in range(n - 1):
        r = rng.random()
        if r < 0.2:
            zones.append(zone)
        elif r < 0.3:
            zones.append("UTC")
        elif r < 0.55:
            zones.append(rng.choice(DSTZ))
        else:
            zones.append(random_zone(rng, zones))
    dur = pick_duration(rng)
    if rng.random() < 0.5:
        s, e = clamp_hours(lo - rng.choice([0, 15, 30, 60, 90, 120, 180]),
                           hi + rng.choice([0, 15, 30, 60, 120, 180, 240, 360]))
    else:
        s, e = regular_hours(rng)
    days = ensure_day(culture_days(rng, zone), d.weekday(), rng, 0.93)
    org = make_participant(names[0], zone, s, e, days)
    grid = window_grid(d, zone)
    cells = org_avail_cells(org, grid)
    near = [g for g in cells if abs((g - T).total_seconds()) <= 4 * 3600]
    if near and rng.random() < 0.5:
        anchor = rng.choice(near)
    elif cells:
        anchor = rng.choice(cells)
    else:
        anchor = rng.choice(grid) if grid else None
    parts = [org]
    build_others(rng, parts, names[1:], zones[1:], d, anchor, dur, 0.75)
    return {"date": d.isoformat(), "duration_min": dur, "participants": parts}


def fam_dst_part(rng, n):
    pz = rng.choice(DSTZ)
    T = pick_transition(rng, pz)
    if T is None:
        return None
    oz = random_zone(rng, [pz])
    if oz == pz:
        oz = rng.choice(ZONES)
    od = T.astimezone(zi(oz)).date()
    d = od + timedelta(days=rng.choices([0, -1, 1], weights=[60, 20, 20])[0])
    names = pick_names(rng, n)
    zones = [oz, pz]
    for _ in range(n - 2):
        zones.append(random_zone(rng, zones))
    order = zones[1:]
    rng.shuffle(order)
    zones = [zones[0]] + order
    dur = pick_duration(rng)
    s, e = regular_hours(rng)
    days = ensure_day(culture_days(rng, oz), d.weekday(), rng, 0.93)
    org = make_participant(names[0], oz, s, e, days)
    grid = window_grid(d, oz)
    cells = org_avail_cells(org, grid)
    near = [g for g in grid if abs((g - T).total_seconds()) <= 3 * 3600]
    if near and rng.random() < 0.45:
        anchor = rng.choice(near)
        # let the organizer work then too
        s2, e2, wd = anchored_hours(rng, oz, anchor, dur)
        org = make_participant(names[0], oz, s2, e2, ensure_day(days, wd, rng, 0.95))
    elif cells:
        anchor = rng.choice(cells)
    else:
        anchor = rng.choice(grid) if grid else None
    parts = [org]
    build_others(rng, parts, names[1:], zones[1:], d, anchor, dur, 0.75)
    return {"date": d.isoformat(), "duration_min": dur, "participants": parts}


def fam_gap(rng, n):
    """Tight items: organizer's hours straddle the skipped / repeated wall time on the change day."""
    zone = rng.choice(DSTZ)
    T = pick_transition(rng, zone)
    if T is None:
        return None
    adate, lo, hi = _transition_walls(zone, T)
    d = adate
    n = min(n, 4)
    names = pick_names(rng, n)
    s, e = clamp_hours(lo - rng.choice([0, 0, 15, 30, 45, 60, 90, 120]),
                       hi + rng.choice([0, 0, 15, 30, 45, 60, 90, 120]))
    days = ensure_day(culture_days(rng, zone), d.weekday(), rng, 0.97)
    org = make_participant(names[0], zone, s, e, days)
    grid = window_grid(d, zone)
    m = avail_mask(org, grid)
    # longest run of organizer availability
    best, run = 0, 0
    for i, ok in enumerate(m):
        run = run + 1 if ok and (run == 0 or grid[i] - grid[i - 1] == Q) else (1 if ok else 0)
        best = max(best, run)
    L = best * 15
    if L == 0:
        return None
    dur = L + rng.choice([0, 0, 0, -15, 15, 15, 30, -30, -60, 60])
    dur = max(15, min(240, dur))
    cells = [g for g, ok in zip(grid, m) if ok]
    anchor = cells[0] if rng.random() < 0.5 else rng.choice(cells)
    parts = [org]
    for nm in names[1:]:
        r = rng.random()
        if r < 0.3:
            z = "UTC"
        elif r < 0.5:
            z = zone
        else:
            z = random_zone(rng, [zone])
        if rng.random() < 0.3:
            s2, e2 = 0, 1425
            wd = anchor.astimezone(zi(z)).weekday()
        else:
            lo2 = anchor.astimezone(zi(z))
            w = wall_min(lo2)
            wd = lo2.weekday()
            s2, e2 = clamp_hours(w - rng.choice([0, 0, 30, 60, 120, -15, -30, -45, -60]),
                                 w + L + rng.choice([0, 60, 120, 240, -15, -30]))
        dd = ensure_day(culture_days(rng, z), wd, rng, 0.97)
        parts.append(make_participant(nm, z, s2, e2, dd))
    return {"date": d.isoformat(), "duration_min": dur, "participants": parts}


def fam_dateline(rng, n):
    if rng.random() < 0.6:
        oz, others = rng.choice(FAR_EAST), FAR_WEST
    else:
        oz, others = rng.choice(FAR_WEST), FAR_EAST
    d = random_date(rng)
    if rng.random() < 0.6:
        target = rng.choice([0, 4, 5, 6, 0, 4])
        d = d + timedelta(days=(target - d.weekday()) % 7)
        if d > DATE_MAX:
            d -= timedelta(days=7)
    n = min(n, 5)
    names = pick_names(rng, n)
    zones = [oz]
    for _ in range(n - 1):
        r = rng.random()
        zones.append(rng.choice(others) if r < 0.7 else random_zone(rng, zones))
    dur = pick_duration(rng)
    if rng.random() < 0.5:
        s, e = regular_hours(rng)
    else:
        s, e = clamp_hours(rng.choice([360, 420, 480]), rng.choice([1140, 1200, 1260, 1320]))
    days = ensure_day(culture_days(rng, oz), d.weekday(), rng, 0.9)
    org = make_participant(names[0], oz, s, e, days)
    grid = window_grid(d, oz)
    cells = org_avail_cells(org, grid)
    anchor = rng.choice(cells) if cells else None
    parts = [org]
    for nm, z in zip(names[1:], zones[1:]):
        if anchor is not None and rng.random() < 0.6:
            s2, e2, wd = anchored_hours(rng, z, anchor, dur)
            dd = culture_days(rng, z)
            if rng.random() < 0.6:
                dd = ensure_day(dd, wd, rng, 1.0)
        else:
            s2, e2 = regular_hours(rng)
            dd = culture_days(rng, z)
        parts.append(make_participant(nm, z, s2, e2, dd))
    return {"date": d.isoformat(), "duration_min": dur, "participants": parts}


FAMILIES = [(fam_office, 30), (fam_dst_org, 27), (fam_dst_part, 12), (fam_gap, 14), (fam_dateline, 17)]
DSTZ = None


# ---------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------

def valid(problem):
    if problem is None:
        return False
    if set(problem) != {"date", "duration_min", "participants"}:
        return False
    try:
        d = Date.fromisoformat(problem["date"])
    except Exception:
        return False
    if not (DATE_MIN <= d <= DATE_MAX) or len(problem["date"]) != 10:
        return False
    dur = problem["duration_min"]
    if not isinstance(dur, int) or dur % 15 or not (15 <= dur <= 240):
        return False
    ps = problem["participants"]
    if not (2 <= len(ps) <= 6):
        return False
    names = [p["name"] for p in ps]
    for i, a in enumerate(names):
        if not a:
            return False
        for j, b in enumerate(names):
            if i != j and a.lower() in b.lower():
                return False
    for p in ps:
        if set(p) != {"name", "zone", "start", "end", "days"}:
            return False
        if p["zone"] not in ZONES:
            return False
        for k in ("start", "end"):
            t = p[k]
            if len(t) != 5 or t[2] != ":" or int(t[3:]) not in (0, 15, 30, 45) or not (0 <= int(t[:2]) <= 23):
                return False
        if not parse_hm(p["start"]) < parse_hm(p["end"]) <= 1425:
            return False
        if not p["days"] or len(set(p["days"])) != len(p["days"]) or any(x not in DAYS for x in p["days"]):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------
# Prompt rendering
# ---------------------------------------------------------------------------------------------------------

def days_long(days):
    idx = sorted(DAYS.index(x) for x in days)
    if len(idx) == 7:
        return "every day of the week"
    s = set(idx)
    if len(idx) >= 3:
        for f in range(7):
            if set((f + i) % 7 for i in range(len(idx))) == s:
                return "%s to %s" % (FULL[f], FULL[(f + len(idx) - 1) % 7])
    names = [FULL[i] for i in idx]
    if len(names) == 1:
        return "%s only" % names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def days_short(days):
    idx = sorted(DAYS.index(x) for x in days)
    return ", ".join(DAYS[i] for i in idx)


def dur_adj(m):
    if m % 60 == 0:
        return "%d-hour" % (m // 60)
    return "%d-minute" % m


def dur_noun(m):
    if m < 60:
        return "%d minutes" % m
    h, r = divmod(m, 60)
    hs = "1 hour" if h == 1 else "%d hours" % h
    return hs if r == 0 else "%s %d minutes" % (hs, r)


def render(rng, problem):
    d = Date.fromisoformat(problem["date"])
    wd = FULL[d.weekday()]
    ps = problem["participants"]
    o = ps[0]
    dur = problem["duration_min"]
    topic = rng.choice(TOPICS)
    style = rng.randrange(5)
    sep = rng.choice(["–", " to "])

    def hrs(p):
        return "%s%s%s" % (p["start"], sep, p["end"])

    if style == 0:
        lines = ["I'm %s and I'm organizing a %s %s for %s, %s. That date is on my own calendar in %s. "
                 "Here is everyone's availability, in each person's local time (I'm listed first):"
                 % (o["name"], dur_adj(dur), topic, wd, problem["date"], o["zone"]), ""]
        for i, p in enumerate(ps):
            tag = " (organizer)" if i == 0 else ""
            lines.append("- %s%s: %s, working hours %s, %s" % (p["name"], tag, p["zone"], hrs(p), days_long(p["days"])))
        lines += ["", rng.choice(["What's the earliest slot that works for all of us?",
                                  "When is the earliest we can meet?",
                                  "Can you find the earliest time that works for everyone?"])]
        return "\n".join(lines)
    if style == 1:
        lines = ["Scheduling request", "",
                 "Organizer: %s" % o["name"],
                 "Meeting date: %s (%s), a calendar date in the organizer's time zone" % (problem["date"], wd),
                 "Length: %s" % dur_noun(dur), "",
                 "Participants (organizer first):"]
        for i, p in enumerate(ps):
            lines.append("%d. %s — time zone %s, works %s, %s" % (i + 1, p["name"], p["zone"], hrs(p),
                                                                           days_long(p["days"])))
        lines += ["", "Please find the earliest possible start time for this %s." % topic]
        return "\n".join(lines)
    if style == 2:
        lines = ["%s wants to book a %s %s on %s (a %s in %s's time zone, %s). %s is the organizer. "
                 "Everyone's working hours are below, in their own local time."
                 % (o["name"], dur_adj(dur), topic, problem["date"], wd, o["name"], o["zone"], o["name"]), "",
                 "| Participant | Time zone | Working hours | Working days |",
                 "|---|---|---|---|"]
        for i, p in enumerate(ps):
            tag = " (organizer)" if i == 0 else ""
            lines.append("| %s%s | %s | %s | %s |" % (p["name"], tag, p["zone"], hrs(p), days_short(p["days"])))
        lines += ["", "When is the earliest the meeting can start?"]
        return "\n".join(lines)
    if style == 3:
        bits = ["quick one: need a %s slot on %s (%s) for a %s. i'm %s, the organizer, based in %s, and i work %s, %s."
                % (dur_adj(dur), problem["date"], wd, topic, o["name"], o["zone"], hrs(o), days_long(o["days"]))]
        for p in ps[1:]:
            bits.append("%s is in %s and works %s, %s." % (p["name"], p["zone"], hrs(p), days_long(p["days"])))
        bits.append("the date is my date, in my zone. what's the earliest time that works?")
        return " ".join(bits)
    lines = ["Find the earliest start for a meeting.",
             "Date: %s, %s (the organizer's local calendar date)" % (wd, problem["date"]),
             "Duration: %d minutes" % dur,
             "Organizer: %s — %s, %s%s%s, %s" % (o["name"], o["zone"], o["start"], sep, o["end"],
                                                      days_long(o["days"])),
             "Also attending:"]
    for p in ps[1:]:
        lines.append("  * %s — %s, %s%s%s, %s" % (p["name"], p["zone"], p["start"], sep, p["end"],
                                                        days_long(p["days"])))
    lines.append("All hours are local to each person.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------

def generate(n: int, seed: int) -> list[dict]:
    global DSTZ
    if DSTZ is None:
        DSTZ = dst_zones()
    rng = random.Random(seed)
    fams = [f for f, _ in FAMILIES]
    weights = [w for _, w in FAMILIES]
    seen = set()
    items = []
    while len(items) < n:
        want_none = rng.random() < 0.13
        chosen = None
        for attempt in range(500):
            if attempt % 80 == 0:
                fam = rng.choices(fams, weights=weights)[0]
                cnt = pick_count(rng)
            prob = fam(rng, cnt)
            if not valid(prob):
                continue
            key = json.dumps(prob, sort_keys=True)
            if key in seen:
                continue
            ans, grid = solve(prob)
            if (ans["start_utc"] is None) != want_none and attempt < 499:
                continue
            chosen = (prob, ans, key)
            break
        if chosen is None:
            continue
        prob, ans, key = chosen
        seen.add(key)
        items.append({"prompt": render(rng, prob), "problem": prob, "answer": ans})
    return items
```
