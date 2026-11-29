"""Watch the FIRST pretrain arm and advance the pipeline only if it lands.

WHY THIS EXISTS
===============
Three deltakeep pretrain arms diverged at LR 3e-4 and burned 12 GPU-hours.
The measured fix is LR 3e-5 (the 800-step probe: 36 minutes, 0.6 h of quota,
loss 10.3475 -> 5.8814 -> 6.1708, no divergence). The three arms are being
re-run at that LR.

The arms cost ~4.03 h of session-time EACH and the account has 15.05 h of
weekly quota left, so all three fit (12.1 h) - but only just. The risk that
makes the ordering matter is a LATE divergence: if the run is healthy to
step 2,000 and then walks away, G0l fires at ~40% of the run and the arm
has already burned ~1.5 h. Three arms in that state would waste ~4.5 h and
leave 10.5 h - which is NOT enough to re-run all three (12.1 h) before the
quota refreshes on 2026-12-05.

So the arms are run IN ORDER: `pretrain-s13` alone first, and the other two
only once it has PROVED itself. The total wall-clock is the same either way
(s13 alone for 4.03 h, then s7331 + seat concurrently for 4.03 h), and the
quota is the same (12.1 h) - but the failure mode is different. If the
configuration is bad, we find out having spent 1.5 h, not 4.5 h.

WHAT IT DOES
============
  1. polls `pretrain-s13`'s status every POLL seconds
  2. when it is COMPLETE, downloads its log and reads THREE things:
       - "G0l DIVERGENCE DETECTED" / "ABORTED BY G0l"  -> it diverged
       - "CKPT_UPLOAD_VERIFY OK"                        -> the checkpoint landed
  3. ONLY IF the run did not diverge AND the checkpoint was verified:
       - pushes `pretrain-s7331` and `pretrain-seat`
       - starts the pipeline runner, which takes it to the SFT arm
  4. if the run diverged or ended badly, it STOPS and says so. It does not
     push anything else and it does not start the runner.

Read and write only on the owner's own account (`main` = karthikeyanv2k).
No family account is touched.

Usage:
    python runs/_watch_and_advance.py
    python runs/_watch_and_advance.py --poll 120 --once
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

ALIAS = "main"
OWNER = ACCOUNT_OWNER[ALIAS]
# (kernel slug on Kaggle, the --arm name of the builder)
PRIMARY = ("dk-pretrain-s13", "pretrain-s13")
OTHERS = [("dk-pretrain-s7331", "pretrain-s7331"),
          ("dk-pretrain-seat", "pretrain-seat")]
LOG = ROOT / "runs" / "watch.log"

GPU_LIMIT = "session count"
DONE = "successfully pushed"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def status(slug: str) -> str:
    _rc, out = kag(ALIAS, ["kernels", "status", f"{OWNER}/{slug}"])
    return (out or "").strip()


def fetch_log(slug: str) -> str:
    _rc, out = kag(ALIAS, ["kernels", "logs", f"{OWNER}/{slug}"])
    return out or ""


def push_arm(slug: str, arm: str, tries: int = 5) -> bool:
    """Push one pretrain arm, retrying if Kaggle refuses for the session
    limit. A refusal is NOT a failure - it is a queue."""
    d = ROOT / "kaggle" / slug
    if not (d / "kernel.py").exists():
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_train_kernels.py"),
             "--arm", arm],
            capture_output=True, text=True, cwd=str(ROOT))
        if r.returncode != 0:
            log(f"  {slug}: GENERATE FAILED: {(r.stderr or '')[-300:]}")
            return False
    for i in range(tries):
        rc, out = kag(ALIAS, ["kernels", "push", "-p", str(d)])
        low = (out or "").lower()
        if DONE in low:
            log(f"  {slug}: PUSHED")
            return True
        if GPU_LIMIT in low:
            log(f"  {slug}: DEFERRED by the session limit (attempt {i+1}/{tries})")
            time.sleep(120)
            continue
        log(f"  {slug}: PUSH FAILED: {(out or '')[-400:]}")
        return False
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--once", action="store_true",
                    help="check once and exit (do not push)")
    args = ap.parse_args()

    slug0 = PRIMARY[0]
    log(f"watching {OWNER}/{slug0} every {args.poll}s")
    while True:
        st = status(slug0)
        log(f"{slug0}: {st}")
        if "COMPLETE" in st:
            text = fetch_log(slug0)
            (ROOT / "kaggle" / f"_log_{slug0}.json").write_text(
                text, encoding="utf-8")
            diverged = ("DIVERGED" in text) or ("G0l FAILED" in text)
            uploaded = "CKPT_UPLOAD_VERIFY OK" in text
            log(f"diverged={diverged}  checkpoint_verified={uploaded}")
            for pat in ("G0k", "G0d", "G0l", "CKPT_UPLOAD_VERIFY",
                        "step 5444/", "ABORTED"):
                for line in text.splitlines():
                    if pat in line:
                        log(f"  | {line.strip()[:160]}")
                        break
            if diverged or not uploaded:
                log("NOT advancing. The configuration failed at this LR - "
                    "report this; do not push the other arms.")
                return 2
            if args.once:
                log("--once: not pushing.")
                return 0
            log("the first arm landed. Pushing the other two, then the runner.")
            for slug, arm in OTHERS:
                push_arm(slug, arm)
            subprocess.run([sys.executable,
                            str(ROOT / "scripts" / "pipeline_runner.py"),
                            "--interval", "90"], cwd=str(ROOT))
            return 0
        if any(s in st for s in ("ERROR", "CANCELLED", "TIMEOUT", "FAILED")):
            log(f"{PRIMARY} ended badly: {st}. Not advancing.")
            return 3
        if args.once:
            return 0
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
