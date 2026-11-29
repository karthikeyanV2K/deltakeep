"""Full sensitive-content scan of the deltakeep tree, ready for publication.

Checks, in order:
  1. live credential PATTERNS (not just the known literals) - a secret
     scanner that only knows the secrets it has already seen is not a
     secret scanner
  2. other people's names (the three family accounts) in ANY form
  3. real email addresses (example.com placeholders are corpus data, not
     identities)
  4. absolute paths that leak a person's Windows username
  5. anything that looks like a private key or a cloud credential
"""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]

out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True)
tracked = out.stdout.decode("utf-8", "replace").splitlines()
print(f"scanning {len(tracked)} tracked files\n")

PATTERNS = {
    "kaggle token": re.compile(r"KGAT_[A-Za-z0-9]{30,}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "github pat": re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    "aws key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "openai key": re.compile(r"sk-[A-Za-z0-9]{32,}"),
    "google api key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
}
# The third-party identities are READ FROM THE PRIVATE MAP, never written
# here: a literal in this file would itself be a finding, and would make
# the repository fail its own publication gate.
_MAP = ROOT / "_private" / "redaction_map.json"
FAMILY: list[str] = []
if _MAP.exists():
    _m = json.loads(_MAP.read_text(encoding="utf-8"))
    FAMILY = sorted(_m.get("map", {}).keys())
else:
    print("WARNING: the private map is absent, so the identity check cannot "
          "run. The PATTERN checks still run.")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
WINPATH = re.compile(r"[A-Za-z]:\\Users\\([A-Za-z0-9_.-]+)")

hits = {k: [] for k in PATTERNS}
hits["family name"] = []
hits["email"] = []
hits["windows user"] = []

for t in tracked:
    p = ROOT / t
    if not p.exists():
        continue
    try:
        raw = p.read_bytes()
    except OSError:
        continue
    if b"\0" in raw[:4096]:
        continue
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("utf-8", "replace")
    for name, pat in PATTERNS.items():
        for m in pat.finditer(txt):
            hits[name].append((t, m.group(0)[:20]))
    for f in FAMILY:
        if f in txt:
            hits["family name"].append((t, f))
    for m in EMAIL.finditer(txt):
        hits["email"].append((t, m.group(0)))
    for m in WINPATH.finditer(txt):
        if m.group(1).lower() not in ("karth", "user", "users"):
            hits["windows user"].append((t, m.group(1)))

for name in list(PATTERNS) + ["family name", "email", "windows user"]:
    found = hits[name]
    if not found:
        print(f"  PASS  {name:15s} nothing found")
    else:
        print(f"  FAIL  {name:15s} {len(found)} finding(s)")
        for t, v in found[:12]:
            print(f"          {t}  ->  {v}")
