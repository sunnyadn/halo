"""Subprocess entry: import one generator file, call generate(n, seed, **kwargs), write the items as JSON to a file."""

import importlib.util
import json
import sys

path, n, seed, kwargs, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), json.loads(sys.argv[4]), sys.argv[5]
spec = importlib.util.spec_from_file_location("generator_under_test", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
items = mod.generate(n, seed, **kwargs)
with open(out, "w") as f:
    json.dump(items, f, ensure_ascii=False, sort_keys=True)
