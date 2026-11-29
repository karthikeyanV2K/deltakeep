"""Compare the LEAKED token literals against the LIVE token files on disk.

Read-only. Answers one question: are the tokens that were committed to git
still the tokens this machine is using? That decides whether rotation can be
done safely and automatically, or whether the owner must mint new ones first.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "_private" / "redaction_map.json").read_text(encoding="utf-8"))
toks = m["tokens"]
ids = m["map"]

kdir = pathlib.Path.home() / ".kaggle"
live = {}
for f in sorted(kdir.glob("access_token*")):
    try:
        live[f.name] = f.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        continue

print("LIVE token files on this machine:")
for name, val in live.items():
    alias = next((a for a, t in toks.items() if t == val), None)
    owner = next((o for o, i in ids.items() if i == val), None)
    print(f"  {name:26s} {val[:14]}...  leaked_alias={alias or 'none'}"
          f"  account={owner or 'owner(main)'}")

print()
print("LEAKED token literals:")
for alias, tok in toks.items():
    present = [k for k, v in live.items() if v == tok]
    state = f"STILL ON DISK in {present}" if present else "not on disk"
    print(f"  {alias:26s} {state}")
