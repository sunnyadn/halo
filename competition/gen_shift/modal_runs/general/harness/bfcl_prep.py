"""Build BFCL v4 single-turn prompts exactly as bfcl-eval's QwenFCHandler does for
Qwen/Qwen3-4B-Instruct-2507-FC (official dataset loader incl. language hint, official _format_prompt).
Run in bfclvenv (CPU). Output: prompts.jsonl with {id, category, group, prompt}."""
import json, sys
from bfcl_eval.utils import load_dataset_entry, get_directory_structure_by_category
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler

CATS = sys.argv[2].split(",")
out = open(sys.argv[1], "w")
for cat in CATS:
    entries = load_dataset_entry(cat)
    n = 0
    for e in entries:
        assert len(e["question"]) == 1, (cat, e["id"])  # single-turn categories only
        inf = QwenFCHandler._pre_query_processing_prompting(None, e)
        msgs = list(inf["message"]) + list(e["question"][0])
        prompt = QwenFCHandler._format_prompt(None, msgs, inf["function"])
        out.write(json.dumps({"id": e["id"], "category": cat, "group": get_directory_structure_by_category(cat),
                              "prompt": prompt}) + "\n")
        n += 1
    print(cat, n)
