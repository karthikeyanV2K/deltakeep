"""Diagnose the byte-level difference between the token files and the map."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "_private" / "redaction_map.json").read_text(encoding="utf-8"))
toks = m["tokens"]

kdir = pathlib.Path.home() / ".kaggle"
for f in sorted(kdir.glob("access_token*")):
    raw = f.read_bytes()
    print(f"{f.name:26s} len={len(raw)} repr={raw!r}")

print()
for alias, tok in toks.items():
    print(f"{alias:26s} len={len(tok)} repr={tok!r}")
