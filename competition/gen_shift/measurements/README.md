# Submitted B adapter and base model

The manifest evaluates B on all 2,000 questions with `--skill tz_worked`. Its JSON result gives the four counts in `scores`.

The files under [worked/](worked/) contain the recorded replies, scores and decoding settings. Each gzip file contains one JSON record with 2,000 predictions. The initial seed 1 pair used a local copy of the retrained adapter. Run `python competition/gen_shift/worked_score.py` to verify the test inputs and rescore the final JSON answers. The script also prints the net gain on questions where the base model ran out of tokens and the results for solvable questions with multiple UTC offsets on H.

The two additional pairs (seeds 0 and 2) used the public adapter. See [commands, exit codes and downloaded revisions](worked/public_runs.json). The checksums are for the uncompressed files.

## Direct-answer comparison with C and the base model

Each file contains all 2,000 replies from one H100 run, the scoring flags, decoding settings and library versions.
The file with no seed suffix uses decoding seed 0. The suffixes mark seeds 1 and 2. The adapter training seed is 1.
Only the local adapter and data directory paths were shortened. All six runs had zero truncated replies.

From the repository root, run `python competition/gen_shift/paired_score.py`. This checks the four eval files, the training file and the rebuilt SFT file, reads
the saved replies, checks the raw counts and prints both scores. To score a new pair of direct-answer output files,
pass their paths as arguments. The script reads the [training file](https://huggingface.co/datasets/sunnyadn/tz-meeting-genshift/resolve/7f3eb5d7ee568490e573171facf4fc7e6ad67b3a/C/train_s1/items.jsonl)
from Hugging Face. For offline use, first run `python competition/gen_shift/inputs_hf.py` online. It caches all five files under `competition/gen_shift/data/`. Each run verifies their SHA-256 hashes.

We added the overlap check after the runs. It compares the schedule of each item with all 2,000 training inputs
(including the 20 held out by Halo). Only participant names are ignored. The check preserves participant order.
It ignores the answers and uses the same rule on both models. All 14 matches in the scored sets are in C.

| Set | Scored items | Base | C adapter | All items | Base | C adapter |
|---|---:|---:|---:|---:|---:|---:|
| A | 500 | 5 | 49 | 500 | 5 | 49 |
| B | 500 | 2 | 70 | 500 | 2 | 70 |
| C | 486 | 246 | 371 | 500 | 258 | 385 |
| H | 500 | 8 | 45 | 500 | 8 | 45 |
| Total | 1,986 | 261 | 535 | 2,000 | 273 | 549 |

The direct-answer command on [C’s model card](https://huggingface.co/sunnyadn/qwen3-4b-tz-genshift-C_s1) prints the raw result,
then the score after removing matches. The latter appears in `official` in new JSON files. Each set has a count
and a denominator. The total weights each item equally. If any input is unavailable or fails verification,
the command stops before loading the model.
