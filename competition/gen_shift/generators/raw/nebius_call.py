import json, sys, urllib.request, pathlib
model, out = sys.argv[1], sys.argv[2]
prompt = pathlib.Path(sys.argv[3]).read_text()
key = pathlib.Path.home().joinpath(".config/nebius/key").read_text().strip()
req = urllib.request.Request("https://api.studio.nebius.com/v1/chat/completions",
    data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.6}).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=1800))
pathlib.Path(out).write_text(r["choices"][0]["message"]["content"])
print(model, r.get("usage"), r["choices"][0].get("finish_reason"))
