# Generator-writer prompt

Part 1 is sent, unchanged, to every model family. Part 2 is for the operator and is never sent.

---

## Part 1: the prompt (send verbatim, with the spec pasted where marked)

You are writing a data generator for a research study. Several programmers will each write one independently from
the same task specification; you will not see theirs and they will not see yours. Your program will be run as is,
with no edits, and every item it produces will be checked against the specification by an independent checker.
Items that are wrong are discarded and counted against your program, so correctness matters more than cleverness.

Write one Python 3.12 file that defines

```python
def generate(n: int, seed: int) -> list[dict]:
```

returning exactly `n` items, each `{"prompt": str, "problem": dict, "answer": dict}`, as defined in the
specification below. Your program must compute every `answer` itself from its `problem`.

Requirements, restated from the specification:

1. Follow the specification exactly: the problem schema and its limits, the meaning of each field, the rules that
   define the answer (including daylight-saving gaps and overlaps), the answer format, the prompt rules and the
   distribution minimums.
2. Standard library only. Use `zoneinfo` for all time-zone conversions; never hard-code UTC offsets or DST dates.
3. Deterministic: all randomness from `random.Random(seed)`; no clock, environment, files or network.
4. `generate(3000, seed)` must finish in under 60 seconds on one CPU core.
5. The prompt must be self-contained natural English, must contain the required verbatim strings, and must not
   describe the output format or state UTC offsets (the harness appends the fixed rules and format text).
6. Make the item set good training and test material for this skill: varied, realistic, and covering the hard cases
   the specification names. How you do that (wording, zones, dates, hours, difficulty mix) is your decision.

Reply with exactly one fenced ```python code block containing the whole file and nothing after it. Put any notes
you want to make in comments at the top of the file.

<<<PASTE THE FULL TEXT OF spec_tz.md HERE>>>

---

## Part 2: operator protocol (not sent)

**Roster.** One generator per model family; the held-out generator H comes from a family not used for A to C.
Suggested: A = Claude Opus (subscription `claude -p`), B = a GPT model (Codex subscription, `codex exec`),
C = an open model on Nebius (e.g. Kimi K2 or Llama), H = a different open model on Nebius (e.g. DeepSeek).
Avoid a Qwen-family writer, since the student is Qwen3-4B.

**Isolation.** Run each writer in a fresh, empty directory with no access to this repository: not `reference.py`,
not `gen_example.py`, not another generator, not validation output. Send a single turn. Where the client can run
tools (Claude Code, Codex), either disable tools or accept that the family self-tested; record which was done per
family, because it is a difference between arms.

**Saving.** Save the code block as `generators/<NAME>.py` exactly as returned. Record model id, date, client, and
the sha256 of the raw reply in `generators/PROVENANCE.md`.

**Allowed follow-ups (each one counted and recorded):**

- *Crash repair, at most one per generator.* If `generate(10, 0)` raises or returns the wrong shape, send the
  traceback only ("Your program raised this error; reply with the corrected full file.") and nothing about
  answers.
- *Spec clarification, at most one round for the whole pilot* (plan.md kill line 1). If a generator's
  disagreement rate is high because the spec was ambiguous, edit the spec (bump its version, add the clarifying
  sentence), re-send the edited spec to **every** writer, including those that already passed, and regenerate all
  data. Never send item-level feedback or expected answers: that would leak the reference into the generators.

**Freeze.** After the last accepted reply and before any training: `uv run python manifest.py --train
A=generators/A.py B=generators/B.py C=generators/C.py --heldout H=generators/H.py --out generators/MANIFEST.json`,
then commit the manifest or post its printed hash. `matrix.py --manifest` refuses to run if any file has changed.

**LLM call budget for skill 1:** 4 writer calls, plus at most 4 crash repairs, plus at most 4 re-sends after the one
clarification round, so 4 to 12 calls. Skill 2, if reached, needs the same again.
