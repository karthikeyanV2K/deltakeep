"""Prove the two deltakeep pretrain-kernel fixes, locally, before they are
pushed to Kaggle.

FIX 1 (G0k): the Kaggle CLI invocation. The old call was
    [sys.executable, "-m", "kaggle", ...]
which is BROKEN on the Kaggle image (kaggle 2.0.2 has no `__main__`). The
new code resolves a working invocation at RUN TIME and fails fast (G0k)
if none exists. This checks:
  T1. the generated kernel contains NO `[sys.executable, "-m", "kaggle"]`
      call site;
  T2. it DOES contain the G0k resolution and the G0l divergence guard;
  T3. the resolution logic, run on THIS machine, picks an invocation that
      actually works (rc=0 on `--version`);
  T4. NEGATIVE CONTROL: the resolution logic correctly REJECTS an
      invocation that does not work - simulated by a candidate that is
      guaranteed to fail.

FIX 2 (G0l): the divergence guard. The generated kernel must abort on a
diverged loss series and must NOT abort on a healthy one. This replays the
REAL series (the three diverged deltakeep arms and df_lite's healthy P4
craft run) through the EXACT class embedded in the generated kernel.

Exit code 0 = all cases pass.
"""
from __future__ import annotations

import ast
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = ROOT / "kaggle"
GEN = ROOT / "scripts" / "build_train_kernels.py"

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def log_text(path: pathlib.Path) -> str:
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip().lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = __import__("json").loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks) if chunks else t


print("=" * 76)
print("1. regenerate the three pretrain kernels")
print("=" * 76)
for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    r = subprocess.run(
        [sys.executable, str(GEN), "--arm", arm],
        capture_output=True, text=True, cwd=str(ROOT))
    ok = r.returncode == 0
    check(f"{arm}: kernel regenerated", ok,
          (r.stdout or r.stderr or "").strip()[-140:])

print()
print("=" * 76)
print("2. the generated kernel: FIX 1 (the Kaggle CLI)")
print("=" * 76)
for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    kp = KAG / f"dk-{arm}" / "kernel.py"
    if not kp.exists():
        check(f"{arm}: kernel.py exists", False, str(kp))
        continue
    src = kp.read_text(encoding="utf-8", errors="replace")
    # a CALL SITE is a subprocess.run() whose argv starts with the broken
    # form. The candidate list and the explanatory comments may legitimately
    # mention the broken form - they are the fix, not the bug.
    bad = re.findall(r"subprocess\.run\(\s*\[\s*sys\.executable,\s*\"-m\",\s*\"kaggle\"",
                     src)
    check(f"{arm}: no subprocess.run([sys.executable, '-m', 'kaggle']) remains",
          not bad, f"{len(bad)} found")
    check(f"{arm}: uses KAG_CLI", src.count("[*KAG_CLI") >= 3,
          f"{src.count('[*KAG_CLI')} call sites")
    check(f"{arm}: has the G0k fail-fast gate",
          "G0k FAILED" in src and "_KAG_CANDIDATES" in src)
    check(f"{arm}: has the G0l divergence guard",
          "class DivergenceGuard" in src and "G0l DIVERGENCE DETECTED" in src)
    check(f"{arm}: a diverged run publishes NO checkpoint",
          "if DIVERGED:" in src and "No checkpoint published" in src)
    # the file must still parse
    try:
        ast.parse(src)
        check(f"{arm}: kernel.py parses", True)
    except SyntaxError as e:
        check(f"{arm}: kernel.py parses", False, str(e))

print()
print("=" * 76)
print("3. the resolution logic, run HERE (positive control)")
print("=" * 76)
probe = (
    "import os, sys, json, subprocess, shutil\n"
    "_KAG_CANDIDATES = []\n"
    "_w = shutil.which('kaggle')\n"
    "if _w:\n"
    "    _KAG_CANDIDATES.append([_w])\n"
    "_KAG_CANDIDATES.append([sys.executable, '-m', 'kaggle'])\n"
    "for _cand in _KAG_CANDIDATES:\n"
    "    try:\n"
    "        _r = subprocess.run([*_cand, '--version'], capture_output=True,\n"
    "                            text=True, timeout=180)\n"
    "    except Exception:\n"
    "        continue\n"
    "    if _r.returncode == 0:\n"
    "        print('CHOSEN', ' '.join(_cand)); break\n"
    "else:\n"
    "    print('NONE')\n"
)
r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
chosen = (r.stdout or "").strip()
check("the resolution picks a WORKING invocation", "CHOSEN" in chosen, chosen)
if "CHOSEN" in chosen:
    argv = chosen.split(" ", 1)[1].split(" ")
    v = subprocess.run(argv + ["--version"], capture_output=True, text=True)
    check("the chosen invocation really returns rc=0", v.returncode == 0,
          (v.stdout or v.stderr or "").strip()[:80])

print()
print("=" * 76)
print("4. NEGATIVE CONTROL: a broken candidate must be rejected")
print("=" * 76)
probe_bad = (
    "import os, sys, json, subprocess, shutil\n"
    "_KAG_CANDIDATES = [[sys.executable, '-c', 'import sys; sys.exit(3)']]\n"
    "_KAG_CANDIDATES.append([sys.executable, '-m', 'kaggle'])\n"
    "for _cand in _KAG_CANDIDATES:\n"
    "    try:\n"
    "        _r = subprocess.run([*_cand, '--version'], capture_output=True,\n"
    "                            text=True, timeout=180)\n"
    "    except Exception:\n"
    "        continue\n"
    "    if _r.returncode == 0:\n"
    "        print('CHOSEN', ' '.join(_cand)); break\n"
    "else:\n"
    "    print('NONE')\n"
)
r = subprocess.run([sys.executable, "-c", probe_bad], capture_output=True, text=True)
out = (r.stdout or "").strip()
check("the broken candidate is NOT the one chosen",
      "sys.exit(3)" not in out,
      out[:120])
check("the probe moves on to the next working candidate",
      out.startswith("CHOSEN") and "sys.exit(3)" not in out,
      out[:120])

# and the strongest negative control: if EVERY candidate is broken, the
# resolution must report NONE (so G0k can fail fast) rather than silently
# picking a broken one.
probe_allbad = (
    "import os, sys, json, subprocess, shutil\n"
    "_KAG_CANDIDATES = [[sys.executable, '-c', 'import sys; sys.exit(3)']]\n"
    "for _cand in _KAG_CANDIDATES:\n"
    "    try:\n"
    "        _r = subprocess.run([*_cand, '--version'], capture_output=True,\n"
    "                            text=True, timeout=180)\n"
    "    except Exception:\n"
    "        continue\n"
    "    if _r.returncode == 0:\n"
    "        print('CHOSEN', ' '.join(_cand)); break\n"
    "else:\n"
    "    print('NONE')\n"
)
r = subprocess.run([sys.executable, "-c", probe_allbad], capture_output=True,
                   text=True)
check("if every candidate is broken the resolution reports NONE",
      (r.stdout or "").strip() == "NONE", (r.stdout or "").strip()[:80])

print()
print("=" * 76)
print("5. FIX 2 (G0l): the divergence guard, replayed on REAL series")
print("=" * 76)
# pull the guard class OUT of the generated kernel and exec it, so the thing
# tested is the thing that ships - not a copy of it.
kp = KAG / "dk-pretrain-s13" / "kernel.py"
src = kp.read_text(encoding="utf-8", errors="replace")
tree = ast.parse(src)
cls = next((n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "DivergenceGuard"),
           None)
check("the generated kernel defines DivergenceGuard", cls is not None)
if cls is None:
    print()
    print(f"{PASS} passed, {FAIL} failed")
    sys.exit(1)
ns = {"math": __import__("math")}
exec(compile(ast.Module(body=[cls], type_ignores=[]), "<guard>", "exec"), ns)
Guard = ns["DivergenceGuard"]

FIX = pathlib.Path(r"X:\Ai\df_lite\data\fixtures\diverged_deltakeep_pretrain.json")
if FIX.exists():
    import json
    fx = json.loads(FIX.read_text(encoding="utf-8"))
    for arm, blob in fx["arms"].items():
        g = Guard(vocab_size=blob["vocab_size"])
        fired = None
        for step, loss in blob["series"]:
            if g.update(int(step), float(loss)):
                fired = int(step)
                break
        check(f"{arm}: the SHIPPED guard fires on the real diverged run",
              fired is not None,
              f"step {fired} of {blob['total_steps']}")
        check(f"{arm}: it fires in the first 10% of the run",
              fired is not None and fired / blob["total_steps"] <= 0.10,
              f"{fired / blob['total_steps']:.1%}")
else:
    check("the diverged fixture exists", False, str(FIX))

healthy = pathlib.Path(r"X:\Ai\df_lite\kaggle\out_p4_s2_v1\p4-craft-s2.log")
if healthy.exists():
    RE = re.compile(r"step\s+(\d+)/(\d+)\s+loss\s+([0-9]*\.?[0-9]+)")
    series = [(int(s), float(v)) for s, _t, v in RE.findall(log_text(healthy))]
    g = Guard(vocab_size=16384)
    fired = None
    for step, loss in series:
        if g.update(step, loss):
            fired = int(step)
            break
    check("the SHIPPED guard does NOT fire on the real healthy craft run",
          fired is None, f"{len(series)} windows, fired at {fired}")
else:
    check("the healthy craft log exists", False, str(healthy))

print()
print("=" * 76)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 76)
sys.exit(1 if FAIL else 0)
