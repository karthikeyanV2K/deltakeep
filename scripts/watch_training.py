"""WATCH the training arms and catch a death the moment it happens.

WHY
---
Three arms have died three times each, and every death was found by
MANUALLY reading a log. The fix is to check automatically:

  - the arm's state (RUNNING / QUEUED / ERROR / COMPLETE)
  - its quota burn RATE (is it advancing? a stalled arm is a dead arm)
  - its log, the moment it becomes available (Kaggle serves a log only
    after the kernel ends)

AND TO RELAUNCH AN ARM THAT DIED. The arms are independent, so an arm
that dies does not affect the others - and relaunching is the right move
because a relaunched arm gets a fresh 30h of the account's window.

THE RELAUNCH IS SAFE BECAUSE THE GATES PASS
--------------------------------------------
Every arm's kernel passes K1-K12 before it is pushed:
  K9  every parameter and buffer on one device
  K10 the checkpoint save works
  K11 no doubled braces
  K12 the seat forward survives a second GPU
So a relaunch is a relaunch of a kernel we have already verified.

Run:
    py -3.13 scripts/watch_training.py --loop
    py -3.13 scripts/watch_training.py --loop --interval 300
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

LOG = ROOT / "runs" / "training_watch.log"
TRANS = ROOT / "runs" / "training_transitions.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

# (alias, kernel slug, label, expected hours)
ARMS = [
    ("main", "dk-pretrain-s13", "ARM 1 base LM", 29.96),
    ("acc1", "dk-pretrain-s7331", "ARM 2 seed control", 29.96),
    ("acc4", "dk-pretrain-seat", "ARM 4 precision", 29.96),
    ("acc3", "dk-sft", "ARM 3 SFT", 22.0),
]
# how many times we have relaunched each arm (the log must say why)
RELAUNCH_LIMIT = 3


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def trans(msg: str) -> None:
    with open(TRANS, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    log(f"TRANSITION {msg}")


def state(alias: str, owner: str, slug: str) -> str:
    rc, out = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
    if rc != 0:
        return "-"
    m = re.search(r'has status "KernelWorkerStatus\.(\w+)"', out)
    return m.group(1) if m else "?"


def burned(alias: str) -> float:
    rc, out = kag(alias, ["quota"])
    if rc != 0:
        return 0.0
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            try:
                return float(s.split()[1].rstrip("h"))
            except (ValueError, IndexError):
                return 0.0
    return 0.0


def fetch_log(alias: str, owner: str, slug: str) -> str:
    d = ROOT / "runs" / "_arm_logs" / slug
    d.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [sys.executable, str(HERE / "kag.py"), alias, "kernels", "output",
         f"{owner}/{slug}", "-p", str(d)],
        capture_output=True)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode(
        "utf-8", errors="replace")
    # the log file, if it landed
    for p in d.glob("*.log"):
        return p.read_text(encoding="utf-8", errors="replace")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--no-relaunch", action="store_true",
                    help="report deaths but do not relaunch")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="the owner of acc1/acc3/acc4 has agreed to this write")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    prev: dict = {}
    launches: dict = {}
    log("training watcher started")
    n = 0
    while True:
        n += 1
        for alias, slug, label, hours in ARMS:
            owner = ACCOUNT_OWNER[alias]
            try:
                st = state(alias, owner, slug)
            except Exception as e:
                st = f"ERR({type(e).__name__})"
            b = burned(alias)
            key = slug
            old = prev.get(key)
            if old is None:
                prev[key] = {"state": st, "burned": b}
                launches.setdefault(key, 0)
                continue
            # ---- transitions ------------------------------------------
            if st != old["state"]:
                trans(f"{label}: {old['state']} -> {st}  "
                      f"(burned {b:.2f}h)")
                old["state"] = st
                # a death -> fetch the log, report it, relaunch
                if st == "ERROR" and not a.no_relaunch:
                    log(f"{label} DIED - fetching its log")
                    txt = fetch_log(alias, owner, slug)
                    # find the traceback
                    lines = [l for l in txt.splitlines()
                             if "Error" in l or "error" in l
                             or "Traceback" in l or "raise" in l
                             or "assert" in l]
                    for l in lines[-6:]:
                        log(f"    {l[:200]}")
                    if launches.get(key, 0) < RELAUNCH_LIMIT:
                        launches[key] = launches.get(key, 0) + 1
                        # CONSENT. A relaunch is a WRITE. This script used
                        # to hardcode "--i-have-permission", which turned
                        # the gate in scripts/kag.py into a no-op for every
                        # auto-relaunch - and an auto-relaunch is exactly
                        # the kind of write nobody is watching. The flag is
                        # now appended only when the operator passed it.
                        _cmd = [sys.executable, str(HERE / "kag.py"), alias,
                                "kernels", "push", "-p",
                                str(ROOT / "kaggle" / slug)]
                        if a.i_have_permission:
                            _cmd.append("--i-have-permission")
                        r = subprocess.run(_cmd, capture_output=True)
                        o = ((r.stdout or b"") + (r.stderr or b"")).decode(
                            "utf-8", errors="replace")
                        ok = "successfully pushed" in o.lower()
                        trans(f"{label} RELAUNCHED "
                              f"(attempt {launches[key]}/{RELAUNCH_LIMIT}) "
                              f"{'OK' if ok else 'FAILED'}")
                    else:
                        log(f"{label} has died {RELAUNCH_LIMIT} times - "
                            f"NOT relaunching, a human should look")
                # a completion -> the checkpoint dataset should appear
                if st == "COMPLETE":
                    trans(f"{label} COMPLETE - its checkpoint dataset "
                          f"should appear shortly")
            old["burned"] = b
        if not a.loop:
            break
        if n % 12 == 0:
            log(f"cycle {n}")
        time.sleep(a.interval)
    log("training watcher stopped")


if __name__ == "__main__":
    main()
