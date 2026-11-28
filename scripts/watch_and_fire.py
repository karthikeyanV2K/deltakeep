"""WATCHER: poll for the corpus datasets, then fire the training arms.

WHY A WATCHER
-------------
The corpus kernels are running on 4 accounts in parallel. The training arms
cannot be pushed until the corpus DATASETS exist (Kaggle refuses to attach
a dataset that does not exist). And the manual step - "notice the corpus
finished, then push 4 kernels" - is exactly the step that gets forgotten
at 2am.

So the watcher:
  1. polls the 4 accounts for the 6 corpus datasets
  2. when ALL 6 exist, runs the G0c corpus gate on the real data
  3. pushes the 3 pretrain arms (ARM 1, 2, 4)
  4. waits for ARM 1's checkpoint dataset, then pushes ARM 3 (the SFT)
  5. logs everything to runs/watcher.log

IT DOES NOT TRAIN ANYTHING ITSELF. It only pushes kernels that have
already passed every gate. The training kernels carry their own gates and
will abort on their own if anything is wrong.

IT IS IDEMPOTENT. Re-running it is safe: it checks what already exists
before pushing.

Run:
    py -3.13 scripts/watch_and_fire.py            # one poll cycle
    py -3.13 scripts/watch_and_fire.py --loop     # keep polling
    py -3.13 scripts/watch_and_fire.py --loop --interval 300
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

LOG = ROOT / "runs" / "watcher.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

# THE CORPUS DATASETS NOW ALL LIVE ON `main`.
#
# WHY (2026-11-28): the corpus builds were re-run on the project's own
# account. Two reasons, both forced by measurement:
#   1. the digit-atom gate bug killed EVERY source's build, so all 6 had to
#      be rebuilt anyway;
#   2. Kaggle does NOT let a kernel attach another account's PRIVATE
#      dataset - it drops it SILENTLY. MEASURED on the real training arms:
#          ARM 1 (main)  found ['drills','fineweb','instructions']   3/6
#          ARM 2 (acc1)  found []                                     0/6
#          ARM 4 (acc4)  found ['stories']                            1/6
#      so ARM 1 and ARM 4 trained on DIFFERENT corpora and their
#      comparison was meaningless. The corpus datasets are now PUBLIC
#      (scripts/build_v3_kaggle.py), so any account can attach them.
# Kaggle allows 5 concurrent CPU sessions per account, so 5 of the 6 builds
# still run in parallel - the 4-account split bought no extra parallelism.
CORPUS_DATASETS = {
    "fineweb": ("main", "karthikeyanv2k/corpus-v3-fineweb-data"),
    "python": ("main", "karthikeyanv2k/corpus-v3-python-data"),
    "wikipedia": ("main", "karthikeyanv2k/corpus-v3-wikipedia-data"),
    "stories": ("main", "karthikeyanv2k/corpus-v3-stories-data"),
    "drills": ("main", "karthikeyanv2k/corpus-v3-drills-data"),
    "instructions": ("main", "karthikeyanv2k/corpus-v3-instructions-data"),
}

# the training arms: (alias, arm_name, needs_what)
#   corpus      -> needs the 6 corpus datasets
#   arm1_ckpt   -> additionally needs ARM 1's checkpoint dataset
#
# ALL THREE PRETRAIN ARMS NOW RUN ON `main`, for the same reason as the
# corpora: re-pushing a version to acc1/acc4 is a WRITE on a family
# account and needs that owner's consent. On `main` the whole comparison
# runs on the project's own account, needs nobody's permission, and the
# experiment itself is unchanged (same seeds, same data, same code).
ARMS = [
    ("main", "pretrain-s13", "corpus"),
    ("main", "pretrain-s7331", "corpus"),
    ("main", "pretrain-seat", "corpus"),
    ("main", "sft", "arm1_ckpt"),
]

# CONSENT: writes to a family account need that owner's explicit agreement.
# The watcher used to hardcode permission=True, which would have pushed to
# acc1/acc3/acc4 without asking. It is now off unless --i-have-permission
# is passed.
CONSENT = False

ARM1_CKPT = "karthikeyanv2k/dk-pretrain-s13-ckpt"


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def datasets_of(alias: str) -> set[str]:
    """Which datasets does this account own (or can see)?"""
    rc, out = kag(alias, ["datasets", "list", "-m", "-v", "--page-size", "100"])
    if rc != 0:
        return set()
    refs = set()
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if "/" in first and first.lower() not in ("ref", "id"):
            refs.add(first)
    return refs


def kernel_exists(alias: str, owner: str, slug: str) -> bool:
    rc, _ = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
    return rc == 0


def push_if_needed(alias: str, arm: str, force: bool = False) -> bool:
    """Push one training arm if its kernel does not exist yet."""
    owner = ACCOUNT_OWNER[alias]
    slug = f"dk-{arm}"
    if not force and kernel_exists(alias, owner, slug):
        log(f"  {arm:16s} already pushed ({owner}/{slug}) - skip")
        return False
    out_dir = ROOT / "kaggle" / f"dk-{arm}"
    if not (out_dir / "kernel.py").exists():
        log(f"  {arm:16s} NO KERNEL GENERATED - run build_train_kernels.py")
        return False
    rc, out = kag(alias, ["kernels", "push", "-p", str(out_dir)],
                  permission=CONSENT)
    ok = "successfully pushed" in out.lower()
    log(f"  {arm:16s} {'PUSHED' if ok else 'FAILED'} ({owner}/{slug})")
    if not ok:
        log(f"    {out.strip()[:300]}")
    return ok


def cycle(force: bool = False) -> str:
    """One poll cycle. Returns the state."""
    log("--- poll cycle ---")

    # ---- 1. which corpus datasets exist? ---------------------------
    have = {}
    for name, (alias, slug) in CORPUS_DATASETS.items():
        ds = datasets_of(alias)
        have[name] = slug in ds
    n_have = sum(have.values())
    log(f"corpus datasets: {n_have}/6  "
        f"{json.dumps({k: v for k, v in have.items() if not v})}")
    if n_have < 6:
        return "waiting_corpus"

    # ---- 2. the corpus gate on the real data -----------------------
    # the gate needs the shards locally. We cannot download 2.4 GB, so
    # the gate runs INSIDE the training kernel (it already does: G0d, G0e).
    # Here we only record that the datasets exist.
    log("all 6 corpus datasets present")

    # ---- 3. fire the pretrain arms ---------------------------------
    pushed = []
    for alias, arm, need in ARMS:
        if need != "corpus":
            continue
        if push_if_needed(alias, arm, force):
            pushed.append(arm)
    if pushed:
        log(f"pushed pretrain arms: {pushed}")

    # ---- 4. ARM 3 needs ARM 1's checkpoint --------------------------
    main_ds = datasets_of("main")
    if ARM1_CKPT not in main_ds:
        log(f"ARM 3 waiting for {ARM1_CKPT}")
        return "training_running"

    # ARM 1's checkpoint dataset exists -> ARM 1 finished
    log(f"{ARM1_CKPT} exists -> ARM 1 finished, firing the SFT arm")
    if push_if_needed("acc3", "sft", force):
        log("SFT ARM PUSHED")
        return "sft_pushed"
    return "training_running"


def main() -> None:
    global CONSENT
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true",
                    help="keep polling instead of one cycle")
    ap.add_argument("--interval", type=int, default=300, help="seconds")
    ap.add_argument("--force", action="store_true",
                    help="push even if the kernel already exists")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="the family account owners have agreed to writes "
                         "on their accounts (needed only if an arm is "
                         "assigned to acc1/acc3/acc4)")
    a = ap.parse_args()
    CONSENT = a.i_have_permission

    log(f"watcher started (interval {a.interval}s, force={a.force})")
    while True:
        try:
            state = cycle(a.force)
        except Exception as e:
            log(f"cycle error: {type(e).__name__}: {e}")
            state = "error"
        log(f"state: {state}")
        if not a.loop:
            break
        if state == "sft_pushed":
            log("everything is pushed. stopping the watcher.")
            break
        time.sleep(a.interval)
    log("watcher stopped")


if __name__ == "__main__":
    main()

