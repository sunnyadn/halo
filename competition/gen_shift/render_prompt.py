"""Print the exact generator-writer prompt: Part 1 of generator_prompt.md with the given spec pasted in."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "<<<PASTE THE FULL TEXT OF spec_tz.md HERE>>>"

spec = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "spec_tz.md").read_text()
doc = (HERE / "generator_prompt.md").read_text()
part1 = doc.split("## Part 1: the prompt (send verbatim, with the spec pasted where marked)\n", 1)[1]
part1 = part1.split("\n---\n", 1)[0].strip()
assert MARK in part1, "marker missing from generator_prompt.md"
sys.stdout.write(part1.replace(MARK, spec.strip()) + "\n")
