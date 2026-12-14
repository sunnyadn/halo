"""build_sft.py with the worked-solution target (plan.md Addendum 6). Same item selection, order and drops."""
import sys

import build_sft
import reference_worked as W
import skills



def build_rows(skill, train_items, exclude_keys, n_train):
    rows, keys, dropped = _orig(skill, train_items, exclude_keys, n_train)
    by_key = {it["key"]: it for it in train_items}
    for row, k in zip(rows, keys):
        it = by_key[k]
        row["messages"][1]["content"] = W.worked_answer(it["problem"], it["answer"])
    return rows, keys, dropped


_orig = build_sft.build_rows
build_sft.build_rows = build_rows

if __name__ == "__main__":
    if "--skill" not in sys.argv:
        sys.argv += ["--skill", "tz_worked"]
    build_sft.main()
