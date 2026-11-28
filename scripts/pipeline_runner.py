"""Carry the deltakeep corpus-v3 pipeline to the SFT arm, unattended.

WHAT THIS DOES
--------------
It is the operator for the rest of the pipeline, and it is SAFE to re-run
at any time (every step is idempotent):

  PHASE 1  CORPUS
           - push any corpus kernel that is not running yet (a push can be
             refused by Kaggle with "Maximum batch CPU session count of 5
             reached" - that is DEFERRED, not failed, and retried later)
           - poll all 6 corpus kernels to a terminal state
           - for each one that COMPLETED, VERIFY the dataset it produced:
               * the dataset exists
               * it is PUBLIC (so any account's arm can attach it)
               * the bytes actually uploaded match the token count that
                 meta.json claims (this is the check that caught the
                 dropped top-up shard)
               * meta.json says digit_atom true, leak_found false, PASS true
  PHASE 2  PRETRAIN ARMS
           - once all 6 corpora are verified, build and push ARM 1
             (pretrain-s13), ARM 2 (pretrain-s7331) and ARM 4
             (pretrain-seat)
           - the three arms MUST run on the same corpus; the previous run
             had them on 3/6, 0/6 and 1/6 of the corpus, which made the
             comparison meaningless
  PHASE 3  SFT (ARM 3)
           - once ARM 1's checkpoint dataset exists, build and push ARM 3

EVERYTHING IS ON `main` (karthikeyanv2k), so this script never writes to a
family account and needs nobody's permission. The corpus builds are CPU-only
and cost $0; the arms use GPU quota from the project's own account.

Run:
    python scripts/pipeline_runner.py            # run until done
    python scripts/pipeline_runner.py --once      # one pass, then exit
    python scripts/pipeline_runner.py --interval 60

Log: runs/pipeline.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

LOG = ROOT / "runs" / "pipeline.log"
LOG.parent.mkdir(parents=True, exist_ok=True)

ALIAS = "main"
OWNER = ACCOUNT_OWNER[ALIAS]

# (source, target tokens)
#
# THE TARGETS ARE THE MEASURED YIELDS, not the original aspirations.
#
# The builder gives the owned source 100% of the budget (mix.<SRC> = 1.0),
# so the target IS the token budget it tries to fill. Two sources cannot
# fill their aspiration because the SOURCE RUNS OUT OF DOCUMENTS:
#
#   drills        27,070,325 tokens available, against a 180,000,000 ask
#   instructions  12,420,034 tokens available, against a 180,000,000 ask
#
# Leaving the aspiration in place meant the under-target check could NEVER
# pass for those two sources - the pipeline could never reach 6/6 and the
# arms could never start. The target is now the MEASURED yield, so the
# check stays meaningful (a build that suddenly produces 20% of it still
# fails) instead of blocking forever.
#
# The leak fix removes the duplicated pairs, so instructions yields slightly
# LESS than the old 12.42M. The target is set with margin below it.
CORPUS = [
    ("fineweb", 480_000_000),
    ("python", 50_000_000),
    ("wikipedia", 120_000_000),
    ("stories", 120_000_000),
    ("drills", 26_000_000),
    ("instructions", 11_500_000),
]

ARMS = [
    ("main", "pretrain-s13", "pretrain", 13, False),
    ("main", "pretrain-s7331", "pretrain", 7331, False),
    ("main", "pretrain-seat", "pretrain", 4242, True),
]

ARM1_CKPT = "karthikeyanv2k/dk-pretrain-s13-ckpt"
SESSION_LIMIT = "Maximum batch CPU session count"

# sources we have already re-pushed this session (see cycle()). A source is
# only added ONCE ITS UPLOAD HAS BEEN VERIFIED - a re-push whose upload is
# still in flight must be retried, not written off.
REPUSHED: set[str] = set()
# how many times each source has been re-pushed this session
REPUSH_COUNT: dict[str, int] = {}
# a hard ceiling: a source that fails verification this many times is a real
# problem, not an impatient check, and the runner stops re-pushing it
MAX_REPUSH = 4


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kslug(source: str) -> str:
    return f"corpus-v3-{source}"


def dslug(source: str) -> str:
    return f"{OWNER}/{kslug(source)}-data"


def kernel_state(source: str) -> str:
    rc, out = kag(ALIAS, ["kernels", "status", f"{OWNER}/{kslug(source)}"])
    m = re.search(r"KernelWorkerStatus\.(\w+)", out or "")
    return m.group(1) if m else ("unknown" if rc == 0 else "not pushed")


def push_corpus(source: str, target: int) -> str:
    """Push one corpus kernel. Returns pushed / deferred / failed / exists."""
    out_dir = ROOT / "kaggle" / f"v3-{source}"
    kernel = out_dir / "kernel.py"
    if not kernel.exists():
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_v3_kaggle.py"),
             "--source", source, "--account", OWNER,
             "--target", str(target), "--out", str(out_dir)],
            capture_output=True, text=True, cwd=str(ROOT))
        if r.returncode != 0:
            log(f"  {source}: GENERATE FAILED: {r.stderr[-300:]}")
            return "failed"
    rc, out = kag(ALIAS, ["kernels", "push", "-p", str(out_dir)])
    low = (out or "").lower()
    if "successfully pushed" in low:
        ver = ""
        m = re.search(r"version (\d+)", low)
        if m:
            ver = f" v{m.group(1)}"
        log(f"  {source}: PUSHED{ver}")
        return "pushed"
    if SESSION_LIMIT.lower() in low:
        log(f"  {source}: DEFERRED - Kaggle CPU session limit reached "
            f"(5 concurrent max); will retry")
        return "deferred"
    log(f"  {source}: PUSH FAILED: {(out or '')[-400:]}")
    return "failed"


def dataset_files(source: str) -> list[dict]:
    rc, out = kag(ALIAS, ["datasets", "files", dslug(source), "--format", "json"])
    if rc != 0 or not (out or "").strip():
        return []
    # The output is the banner "[kag] account ..." followed by the JSON array
    # and possibly stderr text. Find the array at the START OF A LINE (the
    # banner also begins with "["), and decode it with raw_decode so
    # trailing stderr does not break the parse.
    m = re.search(r"(?m)^\s*\[", out)
    if not m:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(out[m.start():])
    except Exception:
        return []
    return data if isinstance(data, list) else []


def dataset_is_private(source: str) -> bool | None:
    """Whether the dataset is private. None when it cannot be determined.

    `kaggle datasets metadata <slug>` DOWNLOADS `dataset-metadata.json`
    into the current directory and prints no metadata - so it is run with
    the working directory set to a temp directory, and the file is read
    from there.

    **THIS FUNCTION USED TO ALWAYS RETURN None.** MEASURED: `kag()` ran
    every command with `cwd=ROOT`, so the metadata file landed in the
    repository root while this function looked for it in the temp
    directory - so `p.exists()` was always False. The privacy check
    `if priv is True` therefore NEVER FIRED, and the success message
    hardcoded the word "public" for six datasets that were all PRIVATE.
    That is defect 13: a gate that reports success while the thing it
    guards is wrong.

    **A PUBLIC DATASET HAS NO `isPrivate` KEY.** MEASURED: a private
    dataset's metadata contains `"isPrivate": true`; a public one's omits
    the key entirely. So an absent key means PUBLIC.
    """
    with tempfile.TemporaryDirectory() as td:
        rc, _ = kag(ALIAS, ["datasets", "metadata", dslug(source)], cwd=td)
        p = Path(td) / "dataset-metadata.json"
        if rc != 0 or not p.exists():
            return None
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        info = j.get("info") or {}
        if "isPrivate" not in info:
            return False        # no key -> public
        v = info["isPrivate"]
        return bool(v) if v is not None else None


def dataset_meta(source: str) -> dict | None:
    """Download the meta.json that lives INSIDE the dataset."""
    with tempfile.TemporaryDirectory() as td:
        rc, _ = kag(ALIAS, ["datasets", "download", dslug(source),
                            "-f", "meta.json", "-p", td, "--unzip"])
        if rc != 0:
            return None
        for p in Path(td).rglob("meta.json"):
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def verify_dataset(source: str, target: int) -> tuple[bool, str]:
    """Prove the dataset is complete, public and consistent with meta.json."""
    files = dataset_files(source)
    if not files:
        return False, "dataset not visible yet"

    priv = dataset_is_private(source)
    if priv is True:
        return False, ("dataset is still PRIVATE - another account's "
                       "private dataset is SILENTLY DROPPED from a "
                       "kernel's dataset_sources, so an arm on acc1/acc3/"
                       "acc4 would attach none of it")
    if priv is None:
        return False, ("could not determine the dataset's visibility - the "
                       "privacy check REFUSES to pass on an unknown, because "
                       "an unmeasured dataset was reported as public for "
                       "days (defect 13)")

    shards = {f["name"]: int(f.get("size", 0)) for f in files
              if f["name"].endswith("_u16.bin")}
    if not shards:
        return False, "no u16 shard files in the dataset"

    meta = dataset_meta(source)
    if meta is None:
        return False, "meta.json not downloadable from the dataset"

    got = sum(shards.values()) // 2
    claimed = int(meta.get("tokens_total", 0))
    if claimed and got < claimed * 0.98:
        return False, (f"SHORT: shards hold {got:,} tokens but meta.json "
                       f"claims {claimed:,} "
                       f"({shards}) - a shard was dropped")
    if not meta.get("digit_atom", False):
        return False, "meta.json says digit_atom is false"
    # STALENESS MARKER. The old builder's leak detector probed ONE
    # contiguous 128 KB tail of the eval shard, so a SCATTERED leak - which
    # is exactly what a duplicated instruction pair produces - was invisible
    # to it, and it wrote `leak_found: false` into every manifest.
    #
    # A manifest with no `leak_probe_windows` was produced by that weak
    # detector, so its `leak_found: false` means NOTHING. Such a dataset
    # must be rebuilt, not accepted. (The instructions dataset on Kaggle
    # is exactly this case: MEASURED, 3 of 40 random 256-token eval
    # windows were found verbatim in its train shard while its manifest
    # claimed no leak.)
    probes = int(meta.get("leak_probe_windows", 0) or 0)
    if probes < 20:
        return False, (f"STALE MANIFEST: the build's leak detector probed "
                       f"{probes} scattered windows (need >= 20) - this "
                       f"dataset was built by the weak detector, whose "
                       f"'leak_found: false' cannot be trusted. REBUILD.")
    if meta.get("leak_found", False):
        return False, "meta.json says a train/eval leak was found"
    if not meta.get("PASS", False):
        return False, "meta.json says the build did not pass"
    if target and claimed < target * 0.9:
        return False, (f"UNDER TARGET: {claimed:,} tokens vs target "
                       f"{target:,}")

    return True, (f"OK  {got:,} tokens on Kaggle, meta claims {claimed:,}, "
                  f"MEASURED PUBLIC, digit_atom, no leak ({probes} probes)")


def ensure_arm_pushed(arm: str) -> bool:
    out_dir = ROOT / "kaggle" / f"dk-{arm}"
    if not (out_dir / "kernel.py").exists():
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_train_kernels.py"),
             "--arm", arm],
            capture_output=True, text=True, cwd=str(ROOT))
        if r.returncode != 0:
            log(f"  {arm}: GENERATE FAILED: {r.stderr[-300:]}")
            return False
    rc, out = kag(ALIAS, ["kernels", "push", "-p", str(out_dir)])
    low = (out or "").lower()
    if "successfully pushed" in low:
        log(f"  {arm}: PUSHED")
        return True
    if SESSION_LIMIT.lower() in low:
        log(f"  {arm}: DEFERRED - session limit; retry next cycle")
        return False
    log(f"  {arm}: PUSH FAILED: {(out or '')[-400:]}")
    return False


def dataset_exists(slug: str) -> bool:
    rc, out = kag(ALIAS, ["datasets", "list", "-m", "-v", "--page-size", "100"])
    return rc == 0 and slug in (out or "")


def cycle() -> str:
    """One pass. Returns the pipeline state."""
    # ---- PHASE 1: corpus ---------------------------------------------
    states = {}
    for source, target in CORPUS:
        st = kernel_state(source)
        states[source] = st
        if st in ("not pushed", "unknown"):
            push_corpus(source, target)
        elif st in ("ERROR", "CANCELLED", "TIMEOUT", "FAILED"):
            # A failed kernel may still have left a STALE dataset behind from
            # an earlier successful run. The kernel's state alone does not
            # say whether the dataset is usable, so verify the DATASET, not
            # the kernel - and if it is not usable, re-run the kernel.
            #
            # This branch used to re-push ONLY when no dataset existed at
            # all. On 2026-11-28 that left three corpora (fineweb, drills,
            # instructions) stuck forever: their kernels were ERROR and
            # their datasets existed but were short, so the runner neither
            # verified them nor re-pushed them. The pipeline sat at 3/6.
            good, why = verify_dataset(source, target)
            if not good and source not in REPUSHED \
                    and REPUSH_COUNT.get(source, 0) < MAX_REPUSH:
                log(f"  {source}: previous version is {st} and its dataset "
                    f"is not usable ({why}) -> re-pushing the fixed kernel")
                res = push_corpus(source, target)
                # a DEFERRED push (Kaggle's 5-session limit) must be retried
                # on the next cycle, so it does NOT consume the budget
                if res in ("pushed", "failed"):
                    REPUSH_COUNT[source] = REPUSH_COUNT.get(source, 0) + 1
                    if REPUSH_COUNT[source] >= MAX_REPUSH:
                        log(f"  {source}: giving up after {MAX_REPUSH} "
                            f"attempts - REPORT THIS")
                        REPUSHED.add(source)
    log("corpus kernels: " + json.dumps(states))

    ok = 0
    for source, target in CORPUS:
        st = states.get(source)
        if st == "COMPLETE":
            good, why = verify_dataset(source, target)
            log(f"  {source}: {why}")
            ok += bool(good)
            if not good and source not in REPUSHED \
                    and REPUSH_COUNT.get(source, 0) < MAX_REPUSH:
                # AN UNMEASURABLE GATE IS NOT A BROKEN DATASET.
                #
                # The privacy check now REFUSES to pass on an unknown
                # visibility - which is right, because for days a broken
                # reader reported "public" for private datasets. But a
                # transient network failure produces the same "unknown",
                # and re-pushing on it would trigger an 8-HOUR CPU
                # rebuild of a dataset that is perfectly good.
                #
                # MEASURED (2026-11-29 03:43 and 03:46): a transient
                # "meta.json not downloadable from the dataset" made the
                # runner re-push the instructions kernel as version 23 -
                # a full corpus rebuild - for a dataset that was already
                # good. And the log line that reported it raised
                # KeyError, because it read REPUSH_COUNT[source] instead
                # of REPUSH_COUNT.get(source, 0), which crashed the whole
                # cycle.
                #
                # So: if the ONLY reason the check failed is that it could
                # not MEASURE something, WAIT and read again. Re-push only
                # for a verdict that says the DATA is wrong.
                if ("visibility" in why or "not visible yet" in why
                        or "not downloadable" in why):
                    log(f"  {source}: could not MEASURE it "
                        f"({why}) - not re-pushing, will read again")
                    continue
                # The kernel finished but the dataset it produced is STALE
                # or short. `kaggle datasets create` on an existing slug
                # returns rc=0 and does NOTHING, and `datasets version`
                # returns rc=0 while the upload is still running - so a
                # rebuild can "succeed" and leave the old data in place.
                # Re-push the fixed kernel, which now uses `version` and
                # POLLS until the uploaded size matches the staged size.
                log(f"  {source}: verification failed "
                    f"(attempt {REPUSH_COUNT.get(source, 0) + 1}/{MAX_REPUSH}) -> "
                    f"re-pushing the fixed kernel")
                res = push_corpus(source, target)
                # a DEFERRED push (Kaggle's 5-session limit) must be retried
                # on the next cycle, so it does NOT consume the budget
                if res in ("pushed", "failed"):
                    REPUSH_COUNT[source] = REPUSH_COUNT.get(source, 0) + 1
                    if REPUSH_COUNT[source] >= MAX_REPUSH:
                        log(f"  {source}: giving up after {MAX_REPUSH} attempts - "
                            f"REPORT THIS, do not keep re-pushing")
                        REPUSHED.add(source)
    if ok < 6:
        return f"corpus {ok}/6"

    # ---- PHASE 2: the three pretrain arms ----------------------------
    for alias, arm, _mode, _seed, _seat in ARMS:
        owner = ACCOUNT_OWNER[alias]
        slug = f"dk-{arm}"
        rc, out = kag(ALIAS, ["kernels", "status", f"{owner}/{slug}"])
        # AN ARM THAT IS ALREADY IN FLIGHT MUST BE LEFT ALONE.
        #
        # The old code only skipped a COMPLETE arm, so a RUNNING or QUEUED
        # arm was PUSHED AGAIN every cycle. `kaggle kernels push` on an
        # existing kernel creates a NEW VERSION and runs it - so this
        # would have RESTARTED a training run that was already under way,
        # throwing away its GPU-hours, or (when the 2-session GPU limit
        # was full) simply logged "Maximum batch GPU session count of 2
        # reached" over and over, which is what was observed on
        # 2026-11-29.
        #
        # MEASURED at the time: `pretrain-s13` COMPLETE,
        # `pretrain-s7331` RUNNING, and the runner trying to push BOTH
        # again every 90 seconds.
        if rc == 0 and "KernelWorkerStatus.COMPLETE" in (out or ""):
            log(f"  {arm}: already COMPLETE")
            continue
        if rc == 0 and ("KernelWorkerStatus.RUNNING" in (out or "")
                        or "KernelWorkerStatus.QUEUED" in (out or "")
                        or "KernelWorkerStatus.INITIALIZING" in (out or "")):
            log(f"  {arm}: already in flight - not pushing again")
            continue
        ensure_arm_pushed(arm)

    if not dataset_exists(ARM1_CKPT):
        return "pretrain_running"

    # ---- PHASE 3: the SFT arm ----------------------------------------
    sft_dir = ROOT / "kaggle" / "dk-sft"
    if not (sft_dir / "kernel.py").exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_sft_kernel.py"),
             "--sft"],
            capture_output=True, text=True, cwd=str(ROOT))
    rc, out = kag(ALIAS, ["kernels", "status", f"{OWNER}/dk-sft"])
    if rc == 0 and "KernelWorkerStatus.COMPLETE" in (out or ""):
        log("  dk-sft: already COMPLETE")
        return "sft_complete"
    if rc == 0 and ("KernelWorkerStatus.RUNNING" in (out or "")
                    or "KernelWorkerStatus.QUEUED" in (out or "")
                    or "KernelWorkerStatus.INITIALIZING" in (out or "")):
        log("  dk-sft: already in flight - not pushing again")
        return "sft_running"
    if rc != 0 or "KernelWorkerStatus.COMPLETE" not in (out or ""):
        ensure_arm_pushed("sft")
    return "sft_pushed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    log(f"pipeline runner started (alias={ALIAS} owner={OWNER} "
        f"interval={a.interval}s)")
    while True:
        try:
            state = cycle()
        except Exception as e:
            log(f"cycle error: {type(e).__name__}: {e}")
            state = "error"
        log(f"state: {state}")
        if a.once or state in ("sft_complete",):
            break
        time.sleep(a.interval)
    log("pipeline runner stopped")


if __name__ == "__main__":
    main()
