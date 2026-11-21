"""Kaggle inventory across all 4 accounts — the Phase 0.2 deliverable.

WHAT THIS DOES
--------------
For each local access-token file, resolve:
  - which account it authenticates as (via `kaggle config view`, which
    introspects the TOKEN, not a local config file)
  - current GPU quota
  - own kernels
  - own datasets
  - whether specific named datasets are reachable

WHY IT LOOKS LIKE THIS
----------------------
Kaggle CLI 2.2.5 does NOT read `access_token` from `KAGGLE_CONFIG_DIR`. Its token
lookup is, in order:
  1. KAGGLE_API_TOKEN   (env; the token itself OR a path to a token file)
  2. ~/.kaggle/access_token
  3. ~/.kaggle/access_token.txt

So the old probe — copy a token into a temp dir and set KAGGLE_CONFIG_DIR —
silently used the DEFAULT token for every file and reported "all four tokens
are one account". That reading was WRONG and was retracted. This script sets
KAGGLE_API_TOKEN explicitly per probe and runs a NEGATIVE CONTROL FIRST: a
bogus token MUST fail before any result here is trusted.

Token values are never printed. Only the account each one authenticates as.

Usage:
  py -3.13 scripts/kaggle_inventory.py
  py -3.13 scripts/kaggle_inventory.py --datasets deltakeep-chain-v18
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

KAGGLE_DIR = Path(os.environ.get("USERPROFILE", str(Path.home()))) / ".kaggle"
PY = sys.executable
BOGUS = "KGAT_" + "0" * 32


def run_cli(token: str, args: list[str], timeout: int = 180) -> tuple[int, str]:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = token          # the ONLY mechanism 2.2.5 honours
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("KAGGLE_CONFIG_DIR", None)
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    try:
        p = subprocess.run([PY, "-m", "kaggle", *args], capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env=env, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "<timeout>"


def username_of(out: str) -> str:
    m = re.search(r"username:\s*(\S+)", out)
    return m.group(1) if m else ""


def quota_of(out: str) -> str:
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            return s
    return ""


def refs_of(out: str, limit: int = 200) -> list[str]:
    refs: list[str] = []
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if first.lower() in ("ref", "id", "title", "name"):
            continue
        if "/" in first:
            refs.append(first)
        if len(refs) >= limit:
            break
    return refs


def probe_dataset(token: str, ref: str) -> tuple[int, str]:
    rc, out = run_cli(token, ["datasets", "files", "-d", ref])
    if rc == 0:
        n = len(out.strip().splitlines())
        return 0, f"REACHABLE ({n} lines of file listing)"
    if "403" in out or "Forbidden" in out:
        return rc, "403 FORBIDDEN"
    return rc, out.strip()[:120]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="",
                    help="comma-separated dataset refs to probe on every account")
    a = ap.parse_args()
    want_datasets = [d.strip() for d in a.datasets.split(",") if d.strip()]

    files = sorted(KAGGLE_DIR.glob("access_token*"))
    tokens: dict[str, list[Path]] = {}
    for f in files:
        tok = f.read_text(encoding="utf-8").strip()
        tokens.setdefault(tok, []).append(f)

    # ---- negative control: a bogus token MUST fail before we trust anything ----
    rc, out = run_cli(BOGUS, ["quota"])
    if rc == 0:
        raise SystemExit("CONTROL FAILED: a bogus token was accepted; "
                         "per-token isolation is broken, refusing to report.")
    print(f"control: bogus token rejected (rc={rc}) -- isolation OK\n")

    print(f"{'token file(s)':44s} {'account':24s} {'gpu quota'}")
    print("-" * 140)
    for tok, paths in tokens.items():
        names = ", ".join(p.name for p in paths)
        digest = hashlib.sha256(tok.encode()).hexdigest()[:12]

        rc_u, out_u = run_cli(tok, ["config", "view"])
        user = username_of(out_u) if rc_u == 0 else f"<config rc={rc_u}>"

        rc_q, out_q = run_cli(tok, ["quota"])
        quota = quota_of(out_q) if rc_q == 0 else f"<quota rc={rc_q}>"

        print(f"{names:44s} {user:24s} {quota}")
        print(f"{'':46s}sha256(token) {digest}...")

        rc_k, out_k = run_cli(tok, ["kernels", "list", "-m",
                                    "--page-size", "100", "-v"])
        krefs = refs_of(out_k) if rc_k == 0 else []
        rc_d, out_d = run_cli(tok, ["datasets", "list", "-m",
                                    "--page-size", "100", "-v"])
        drefs = refs_of(out_d) if rc_d == 0 else []
        print(f"{'':46s}kernels={len(krefs)}  datasets={len(drefs)}")
        if krefs:
            print(f"{'':46s}kernels: {', '.join(krefs[:6])}"
                  f"{' ...' if len(krefs) > 6 else ''}")
        if drefs:
            print(f"{'':46s}datasets: {', '.join(drefs[:6])}"
                  f"{' ...' if len(drefs) > 6 else ''}")

        for ref in want_datasets:
            drc, dmsg = probe_dataset(tok, ref)
            print(f"{'':46s}probe {ref}: {dmsg}")
        print()

    print("(token values are never printed; only the account each one "
          "authenticates as)")


if __name__ == "__main__":
    main()
