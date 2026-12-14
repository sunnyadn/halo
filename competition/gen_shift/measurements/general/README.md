# General benchmark results

[Original score summary](summary.json) · [Model server and benchmark commands](../../modal_runs/general/harness/run_modal.sh) · [Modal configuration and scoring](../../modal_runs/general/modal_genability.py)

We tested the base model and B once on the same Modal H100. The strict scores use IFEval prompt accuracy and GSM8K with eight examples. For tool use, sum the correct counts for BFCL parallel, parallel_multiple and irrelevance. The base model got 185 + 180 + 213 right and B got 182 + 174 + 199 right, a difference of 23 on 640 questions. The summary also gives the other scoring formats. MMLU did not finish and has no score.

The historical command inside the container was

```bash
bash /opt/genability/run_modal.sh base,B_s1 0 /mnt/v/genability/runs/full 'B_s1=/mnt/v/out/B_s1_worked' ifeval,gsm8k,bfcl,mmlu,gsm8kboxed 1
```

These scripts document the run. They refer to the original training volume, which has since been removed. The scheduling evaluation uses the public adapter and needs no Modal account.
