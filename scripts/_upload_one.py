"""Upload ONE corpus dataset and show the kaggle CLI output VERBATIM."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from kag import ACCOUNTS  # noqa: E402

OWNER = {
    "fineweb": ("main", "karthikeyanv2k"),
    "python": ("acc1", "family-acc1"),
    "wikipedia": ("acc3", "family-acc3"),
    "stories": ("acc4", "family-acc4"),
    "drills": ("main", "karthikeyanv2k"),
    "instructions": ("main", "karthikeyanv2k"),
}

src = sys.argv[1]
alias, owner = OWNER[src]
slug = f"corpus-v3-{src}"

train = list((ROOT / "_corpus_dl").glob(f"{src}/**/shard_{src}_train_u16.bin"))
if not train:
    raise SystemExit(f"no shard for {src}")
d = train[0].parent

stage = ROOT / "_stage" / slug
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True, exist_ok=True)
for f in (f"shard_{src}_train_u16.bin", f"shard_{src}_eval_u16.bin",
          "tokenizer-32k-digit.json", "meta.json"):
    p = d / f
    if p.exists():
        shutil.copyfile(p, stage / f)

import json
(stage / "dataset-metadata.json").write_text(json.dumps({
    "title": f"corpus v3 {src} shards",
    "id": f"{owner}/{slug}",
    "licenses": [{"name": "CC0-1.0"}],
    "isPrivate": True,
}, indent=2), encoding="utf-8")

env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = str(Path.home() / ".kaggle" / ACCOUNTS[alias][0])

cmd = [sys.executable, str(HERE / "kag.py"), alias,
       "datasets", "create", "-p", str(stage),
       "-r", "zip", "--dir-mode", "zip"]
# CONSENT: this script used to hardcode "--i-have-permission", which made
# the gate in scripts/kag.py a no-op for every caller. The write now
# happens only when the operator passed the flag to THIS script.
if "--i-have-permission" in sys.argv:
    cmd.append("--i-have-permission")
print("RUNNING:", " ".join(cmd))
print()
r = subprocess.run(cmd, capture_output=True, env=env)
out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", errors="replace")
# strip the progress-bar characters - the Windows cp1252 console cannot
# encode them, and they are noise anyway
out = "".join(c if c.isascii() or c in "\n\r\t" else "?" for c in out)
print(f"rc={r.returncode}")
print("-" * 70)
print(out)
print("-" * 70)
