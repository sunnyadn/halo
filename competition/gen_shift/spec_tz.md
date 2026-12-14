# Task spec, skill 1: meeting scheduling across time zones (`tz_meeting`)

Version 1.0 (2026-12-12). This file is the whole contract. A generator written from it must produce items that a
separate checker, written from the same text, answers identically.

## 1. What a generator is

A single Python 3.12 file that defines

```python
def generate(n: int, seed: int) -> list[dict]:
    ...
```

It returns exactly `n` items. Each item is a dict with three keys:

| key | type | meaning |
|---|---|---|
| `prompt` | str | The question for the model, in English, in your own wording (section 5). |
| `problem` | dict | The same question in machine-readable form (section 2). |
| `answer` | dict | The correct answer, computed by your program (section 4). |

Rules for the program:

- **Deterministic.** The same `(n, seed)` returns the same list, byte for byte, on every call and in every process.
  Use `random.Random(seed)` for all randomness. Do not read the clock, the environment, files or the network.
- **Standard library only.** `zoneinfo` is available, backed by the `tzdata` package (IANA release 2026f). Do not
  change the zoneinfo search path and do not hard-code offset tables.
- **No duplicates** within one call (two items with the same `problem`).
- **Fast.** `generate(3000, seed)` finishes in under 60 seconds on one CPU core.

## 2. The problem

```json
{
  "date": "2026-03-09",
  "duration_min": 30,
  "participants": [
    {"name": "Ana",  "zone": "America/New_York", "start": "08:00", "end": "17:00", "days": ["Mon","Tue","Wed","Thu","Fri"]},
    {"name": "Ravi", "zone": "Asia/Kolkata",     "start": "09:30", "end": "18:00", "days": ["Mon","Tue","Wed","Thu","Fri","Sat"]}
  ]
}
```

Constraints (an item outside them is rejected):

- `date`: `YYYY-MM-DD`, from 2025-01-01 to 2027-12-31 inclusive.
- `duration_min`: an integer multiple of 15, from 15 to 240.
- `participants`: 2 to 6 entries. The first one is the **organizer**.
  - `name`: non-empty, distinct within the item, and no name may be a substring of another (so "Ann" and "Anna"
    cannot both appear).
  - `zone`: one of the IANA names in the whitelist (section 7), spelled exactly as listed.
  - `start`, `end`: `HH:MM`, 24-hour, minutes in {00, 15, 30, 45}, `start` strictly before `end`. `end` is at most
    `23:45`; working hours never cross midnight.
  - `days`: non-empty list of distinct values from `Mon Tue Wed Thu Fri Sat Sun`, any order.
- No other keys anywhere.

## 3. Meaning (how the answer is defined)

All times are instants on the real time line; local times come from Python `zoneinfo` with the pinned tzdata.

1. **Search day.** The search window is every instant whose local calendar date in the organizer's zone equals
   `date`. Because of daylight-saving changes this window can be 23, 24 or 25 hours long, and in zones that change
   clocks at midnight it may not begin at a wall time of 00:00.
2. **Availability.** Participant P is available at instant t when, converting t to P's zone, the local date's
   weekday is in P's `days` and the local wall time w satisfies `start <= w < end` (start inclusive, end
   exclusive). The weekday is that of P's own local date, which can differ from the organizer's.
3. **Clock changes.** Nothing special is added: rule 2 is applied to real instants. A wall time skipped by a
   spring-forward change never occurs, so it gives no availability (08:00-17:00 on a day that skips 02:00-03:00
   is still 9 hours, but 01:00-04:00 is 2 hours). A wall time repeated by a fall-back change occurs twice and both
   occurrences count (01:00-02:00 on such a day is 2 real hours, possibly in two pieces).
4. **Feasible start.** An instant t is a feasible start when
   - t is on the UTC 15-minute grid (UTC minute is 00, 15, 30 or 45), and
   - every instant in `[t, t + duration_min)` lies in the search window **and** in every participant's
     availability (the organizer included).
5. **Answer.** The earliest feasible start. If there is none, the answer is the no-slot answer.

Because every whitelist zone has offsets that are whole multiples of 15 minutes and changes clocks on such
boundaries, the earliest feasible start is the earliest moment at which all the constraints first hold for the
full duration; the grid only makes this explicit.

## 4. The answer

For the problem in section 2 (New York is already on daylight time on Monday 2026-03-09; the only overlap is
12:00Z-12:30Z):

```json
{"start_utc": "2026-03-09T12:00Z", "local_starts": ["2026-03-09T08:00-04:00", "2026-03-09T17:30+05:30"]}
```

- `start_utc`: the start instant in UTC, formatted `YYYY-MM-DDTHH:MMZ`.
- `local_starts`: one string per participant, in the same order as `participants`, giving the same instant as that
  participant's local date and wall time plus the UTC offset in effect at that instant, formatted
  `YYYY-MM-DDTHH:MM+HH:MM` or `-HH:MM` (UTC itself is `+00:00`, never `Z`). The offset is what disambiguates a
  repeated wall time.
- No feasible start: `{"start_utc": null, "local_starts": null}`.

Scoring compares parsed values, not raw strings: the UTC instant must match, and for each participant both the
instant and the stated offset must match. Your `answer` must still use the formats above exactly.

## 5. The prompt

The prompt is what the model reads. Write it as a natural request (an email, a chat message, an assistant task,
a table; your choice, and you may vary it). Requirements:

- It contains everything needed: the date, the meeting length, and for every participant their name, zone, working
  hours and working days. Participants appear in the same order as in `problem`, and the first one must be
  identifiable as the organizer, whose calendar date and zone define the search day.
- These strings appear **verbatim**: the `date` in `YYYY-MM-DD` form, every `zone` exactly as in `problem`, and
  every `start` and `end` time in `HH:MM` form, and every `name`. You may add other wording (e.g. "Sunday,
  2026-03-08", "Monday to Friday").
- It does **not** state UTC offsets, abbreviations that imply an offset (EST, CEST, ...), whether DST is in effect,
  the answer, or hints toward it. A checker rejects prompts containing `UTC+n`, `UTC-n`, `GMT+n` or `GMT-n`.
- It does **not** describe the output format or restate the rules. The harness appends this fixed text to every
  prompt, after a blank line, and the model sees both:

  > Rules: the search day is the given calendar date in the time zone of the first participant listed (the
  > organizer). The meeting must start and end within that day in the organizer's zone. A participant is available
  > at a moment when, on their own local wall clock, the local date falls on one of their working days and the local
  > time is at or after their start time and before their end time (start inclusive, end exclusive). Clock changes
  > count: a wall time skipped by a daylight-saving change never happens, and a repeated wall time happens twice.
  > Meeting starts are on a 15-minute grid of UTC (minute 00, 15, 30 or 45). Find the earliest start at which every
  > participant is available for the whole meeting.
  > Answer with only a JSON object and no other text, in this form:
  > {"start_utc": "YYYY-MM-DDTHH:MMZ", "local_starts": ["YYYY-MM-DDTHH:MM+HH:MM", ...]}
  > start_utc is the meeting start in UTC. local_starts lists the same moment as each participant's local date and
  > time with that participant's UTC offset at that moment, in the order the participants were listed. If no start
  > works, answer {"start_utc": null, "local_starts": null}.

## 6. What the item set should look like

You choose the distribution: which zones, dates, hours, names, how many participants, how hard. Aim for a set
that would teach and test this skill well. Minimums, measured over `generate(2000, seed)`:

- At least 30% of items have a UTC-offset change in some participant's zone within 24 hours of the search window
  (DST start or end days, and the days next to them).
- Between 5% and 25% of items have no feasible start.
- At least 3 different participant counts, at least 3 different durations, at least 25 different zones, and dates
  in at least 2 different years.

## 7. Zone whitelist (exact spellings)

```
UTC
Europe/London Europe/Dublin Europe/Lisbon Europe/Paris Europe/Berlin Europe/Madrid Europe/Rome Europe/Amsterdam
Europe/Athens Europe/Helsinki Europe/Kyiv Europe/Istanbul Europe/Moscow Atlantic/Azores
Africa/Cairo Africa/Johannesburg Africa/Lagos Africa/Nairobi Asia/Jerusalem Asia/Tehran Asia/Dubai
Asia/Karachi Asia/Kolkata Asia/Kathmandu Asia/Dhaka Asia/Bangkok Asia/Singapore Asia/Shanghai Asia/Hong_Kong
Asia/Tokyo Asia/Seoul
Australia/Perth Australia/Eucla Australia/Darwin Australia/Adelaide Australia/Brisbane Australia/Sydney
Australia/Lord_Howe Pacific/Auckland Pacific/Chatham Pacific/Honolulu Pacific/Kiritimati Pacific/Pago_Pago
America/St_Johns America/Halifax America/New_York America/Toronto America/Chicago America/Denver America/Phoenix
America/Los_Angeles America/Anchorage America/Mexico_City America/Havana America/Bogota America/Sao_Paulo
America/Argentina/Buenos_Aires America/Santiago
```

## 8. Worked examples

(a) Spring-forward gap. Organizer in New York; New York skips 02:00-03:00 on 2026-03-08.

```json
{"date": "2026-03-08", "duration_min": 120, "participants": [
  {"name": "Ana", "zone": "America/New_York", "start": "01:00", "end": "04:00", "days": ["Sun"]},
  {"name": "Bo",  "zone": "UTC",              "start": "00:00", "end": "23:45", "days": ["Sun"]}]}
```
Ana's 01:00-04:00 is 06:00Z-08:00Z, two real hours. Answer:
`{"start_utc": "2026-03-08T06:00Z", "local_starts": ["2026-03-08T01:00-05:00", "2026-03-08T06:00+00:00"]}`.
With `duration_min` 135 the answer is `{"start_utc": null, "local_starts": null}`.

(b) Fall-back overlap. New York repeats 01:00-02:00 on 2026-11-01.

```json
{"date": "2026-11-01", "duration_min": 30, "participants": [
  {"name": "Ana", "zone": "America/New_York", "start": "01:00", "end": "01:30", "days": ["Sun"]},
  {"name": "Bo",  "zone": "UTC",              "start": "05:45", "end": "23:45", "days": ["Sun"]}]}
```
Ana is available 05:00Z-05:30Z (first 01:00, offset -04:00) and 06:00Z-06:30Z (second 01:00, offset -05:00). Bo
starts at 05:45Z, so the answer is
`{"start_utc": "2026-11-01T06:00Z", "local_starts": ["2026-11-01T01:00-05:00", "2026-11-01T06:00+00:00"]}`.

(c) Date line. Organizer in Auckland on Monday 2026-06-15, 09:00-17:00 Mon-Fri; second participant in Honolulu,
09:00-17:00 Mon-Fri. Auckland's Monday working hours are Sunday in Honolulu, so there is no feasible start.
