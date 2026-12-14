"""Download only the frozen inputs. Validate existing files before use."""
import hashlib
import http.client
import tempfile
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
REV = "7f3eb5d7ee568490e573171facf4fc7e6ad67b3a"
URL = f"https://huggingface.co/datasets/sunnyadn/tz-meeting-genshift/resolve/{REV}"
TRAIN = "C/train_s1/items.jsonl"
INPUT_HASH = "dc17ddbf6ae72940bf88f63f247ecd217eab7f96ed8e08d9b5093a69c47bada5"
EVAL = {
    "A": "add25cc295232705282fced9369677c5ff7217c18d39e42f4e187c8b1b40e388",
    "B": "d0a5098dbaf0e4d84f4591d77a63a36dc92e4c7752dbf246c1a57a3007f96ef0",
    "C": "e659f614a9603d81e15bd7e4474d78309b04f3f42391a34392183a971022443e",
    "H": "e5718f679d656993f215eaec7329ef27e5dc473d51498a527e207c77a4b95d94",
}


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} input checksum mismatch")
    return data


def fetch(root, name, digest):
    path = Path(root) / name
    if path.exists():
        checked(path, digest)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{URL}/{name}", timeout=30) as response:
                data = response.read()
            break
        except (OSError, http.client.HTTPException):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} input checksum mismatch")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return path


def eval_path(group, root=DATA):
    return fetch(root, f"{group}/eval/items.jsonl", EVAL[group])


if __name__ == "__main__":
    for group in EVAL:
        print(eval_path(group))
    print(fetch(DATA, TRAIN, INPUT_HASH))
