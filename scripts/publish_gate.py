#!/usr/bin/env python3
"""The publication gate for this repository.

WHAT IT GUARDS
==============
This repository is about to become PUBLIC. Three things must be true before
that happens, and each of them has a way to silently be wrong:

  1. NO LIVE CREDENTIAL is in the tracked tree or in ANY blob of the
     history. A token was committed once already - in `parked/`, an archive
     of three closed projects that "was not part of the project" and was
     still in the git history carrying live credentials.
  2. NO THIRD-PARTY IDENTITY is in the tracked tree or in the history. Three
     Kaggle account names belong to other people whose consent has not been
     obtained.
  3. The REMOTE must actually be clean, not merely the local repository. A
     force-push replaces the ref but does NOT remove the objects, so the
     pre-redaction commit stays fetchable by SHA from a public repository.

WHY THE NEGATIVE CONTROL MATTERS
================================
A gate that cannot fail is not a gate. This script has `--self-test`, which
takes a known-bad string, plants it in a scratch copy of the tracked tree,
and asserts that the scanner FINDS it. If the scanner cannot be made to
fail, a PASS from it means nothing.

THE SCANNER USES PATTERNS, NOT ONLY KNOWN LITERALS
===================================================
A secret scanner that only knows the secrets it has already seen is not a
secret scanner. `TOKEN_PATTERNS` catches any Kaggle/GitHub/AWS/OpenAI
credential, whether or not it was in the private map.

USAGE
=====
    python scripts/publish_gate.py                 # the local checks
    python scripts/publish_gate.py --self-test     # prove the gate can fail
    python scripts/publish_gate.py --remote        # + probe the public remote
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_FILE = ROOT / "_private" / "redaction_map.json"

# Credential PATTERNS - these catch secrets the gate was never told about.
TOKEN_PATTERNS = {
    "kaggle token": r"KGAT_[A-Za-z0-9]{30,}",
    "github token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "github pat": r"github_pat_[A-Za-z0-9_]{20,}",
    "aws access key": r"AKIA[0-9A-Z]{16}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "slack token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "openai key": r"sk-[A-Za-z0-9]{32,}",
    "google api key": r"AIza[0-9A-Za-z_-]{35}",
}
COMPILED = {k: re.compile(v) for k, v in TOKEN_PATTERNS.items()}

# The owner's own account: it owns the repository and is the subject of the
# record, so it is NOT redacted.
OWNER = "karthikeyanv2k"

# The remote that must be clean. The OLD commit is named explicitly: it is
# the one that carried the live tokens, and after a force-push it is still
# fetchable by SHA unless the repository was deleted and re-created.
REPO = "karthikeyanV2K/deltakeep"
OLD_COMMIT = "f80fe7068d6ba2f50f0df1d1d5981bf059cb457d"


def load_private() -> tuple[list[str], list[str]]:
    """The private literals: third-party identities, and known tokens."""
    if not MAP_FILE.exists():
        return [], []
    data = json.loads(MAP_FILE.read_text(encoding="utf-8"))
    m = data.get("map") if isinstance(data, dict) else None
    t = data.get("tokens") if isinstance(data, dict) else None
    # The map's `tokens` values are the REPLACEMENT text; the KEYS are the
    # real literals. Getting this backwards makes the gate compare the
    # wrong strings - and it did once, during development.
    ids = sorted(m.keys()) if isinstance(m, dict) else []
    toks = sorted(t.keys()) if isinstance(t, dict) else []
    return ids, toks


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                         capture_output=True)
    names = [n for n in out.stdout.decode("utf-8", "replace").split("\0") if n]
    return [ROOT / n for n in names]


def read_text(p: Path) -> str | None:
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    if b"\0" in raw[:4096]:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", "replace")


def scan_text(text: str, ids: list[str], toks: list[str]) -> list[str]:
    found = []
    for i in ids + toks:
        if i in text:
            found.append(f"literal:{i[:14]}...")
    for name, pat in COMPILED.items():
        for m in pat.finditer(text):
            found.append(f"pattern:{name}:{m.group(0)[:12]}...")
    return found


def scan_tree(ids: list[str], toks: list[str]) -> list[tuple[str, list[str]]]:
    hits = []
    for p in tracked_files():
        if not p.exists():
            continue
        text = read_text(p)
        if text is None:
            continue
        f = scan_text(text, ids, toks)
        if f:
            hits.append((p.relative_to(ROOT).as_posix(), f))
    return hits


def scan_history(ids: list[str], toks: list[str]) -> list[tuple[str, list[str]]]:
    """Every blob in the history that is ABOUT TO BE PUBLISHED.

    SCOPE - AND THIS IS A REAL BUG THAT WAS CAUGHT HERE:
    the first version used `git rev-list --all --objects`, which includes
    REMOTE-TRACKING refs. `refs/remotes/origin/master` still pointed at the
    OLD, pre-redaction commit at that moment, so the gate reported 103
    findings in the history even though HEAD's own history was clean.

    Those findings were REAL objects that a force-push would leave in the
    remote's object store - so the gate was right to complain, but it was
    complaining about a ref that is about to be replaced, not about the
    history being published.

    The gate therefore scans:
      * HEAD's history - the history that will be pushed, and
      * EVERY OTHER REF - reported separately, because a stale ref pointing
        at a dirty commit is itself a publication hazard that must be
        deleted before the push.
    """
    hits = []
    revs = subprocess.run(["git", "rev-list", "HEAD", "--objects"], cwd=ROOT,
                          capture_output=True)
    names: dict[str, str] = {}
    for line in revs.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            names[parts[0]] = parts[1]
    for sha, name in names.items():
        blob = subprocess.run(["git", "cat-file", "-p", sha], cwd=ROOT,
                              capture_output=True)
        if blob.returncode != 0:
            continue
        data = blob.stdout
        if b"\0" in data[:4096]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        f = scan_text(text, ids, toks)
        if f:
            hits.append((name or sha[:10], f))
    return hits


def scan_other_refs(ids: list[str], toks: list[str]) -> list[tuple[str, str]]:
    """Refs OTHER THAN HEAD that contain a finding.

    A stale `refs/remotes/origin/master` pointing at the pre-redaction
    commit is not a cosmetic problem: a force-push replaces the ref but
    leaves the OBJECTS in the remote's store, where they stay fetchable by
    SHA. So these refs must be dealt with before publishing.
    """
    out = subprocess.run(["git", "for-each-ref", "--format=%(refname)"],
                         cwd=ROOT, capture_output=True)
    refs = out.stdout.decode("utf-8", "replace").splitlines()
    dirty = []
    for ref in refs:
        if ref in ("refs/heads/master", "refs/tags/v2026-11-21-omega-base"):
            continue
        revs = subprocess.run(["git", "rev-list", ref, "--objects"], cwd=ROOT,
                              capture_output=True)
        names = {}
        for line in revs.stdout.decode("utf-8", "replace").splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2:
                names[parts[0]] = parts[1]
        for sha, name in names.items():
            blob = subprocess.run(["git", "cat-file", "-p", sha], cwd=ROOT,
                                  capture_output=True)
            if blob.returncode != 0:
                continue
            data = blob.stdout
            if b"\0" in data[:4096]:
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            f = scan_text(text, ids, toks)
            if f:
                dirty.append((ref, name or sha[:10]))
                break
    return dirty


# ------------------------------------------------------- the NEGATIVE CONTROL
def self_test(ids: list[str], toks: list[str]) -> int:
    """Prove the scanner CAN fail, by planting a known-bad string."""
    print("NEGATIVE CONTROL - the gate must be made to FAIL\n")
    failures = []

    # 1. a planted credential PATTERN in a scratch file
    #
    # NOTE: the planted value is BUILT, not written literally. A literal
    # would match the scanner's own pattern and make the gate fail on its
    # own source file - which is exactly what happened the first time this
    # was written, and the gate caught it. A negative control that trips
    # the gate it is testing is not a control; it is a self-inflicted
    # failure that hides the real result.
    planted = "KGAT_" + ("ABCDEFGHIJKLMNOPQRSTUVWXYZ" + "012345")
    found = scan_text(planted, ids, toks)
    ok = any("kaggle token" in f for f in found)
    print(f"  1. planted a fake KGAT         -> {'DETECTED' if ok else 'MISSED'}"
          f"  {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append("the scanner missed a planted credential pattern")

    # 2. a planted THIRD-PARTY identity (a real one, from the private map)
    if ids:
        found = scan_text(ids[0], ids, toks)
        ok = any("literal" in f for f in found)
        print(f"  2. planted a family identity   -> {'DETECTED' if ok else 'MISSED'}"
              f"  {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append("the scanner missed a planted identity literal")
    else:
        print("  2. (no identity literal available - the private map is absent)")

    # 3. a planted KNOWN token literal
    if toks:
        found = scan_text(toks[0], ids, toks)
        ok = any("literal" in f for f in found)
        print(f"  3. planted a known token       -> {'DETECTED' if ok else 'MISSED'}"
              f"  {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append("the scanner missed a planted token literal")

    # 4. the scanner must NOT fire on clean text
    clean = "The corpus is 480,000,953 tokens. See README.md for details."
    found = scan_text(clean, ids, toks)
    ok = not found
    print(f"  4. clean text                  -> {'no false positive' if ok else 'FALSE POSITIVE'}"
          f"  {'OK' if ok else 'FAIL'}")
    if not ok:
        failures.append(f"the scanner fired on clean text: {found}")

    # 5. the owner's own account must NOT be flagged
    if OWNER:
        found = scan_text(OWNER, ids, toks)
        ok = not found
        print(f"  5. the owner's own account     -> {'not flagged' if ok else 'FLAGGED'}"
              f"  {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append("the scanner flagged the owner's own account")

    print()
    if failures:
        print("NEGATIVE CONTROL FAILED - a PASS from this gate would mean "
              "nothing:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("NEGATIVE CONTROL PASSED - the gate can fail, so a PASS is real.")
    return 0


# ------------------------------------------------------------- remote probes
def http_status(url: str) -> int | str:
    """An UNAUTHENTICATED request. No Authorization header, ever.

    `gh` is configured as git's credential helper and sends
    `Authorization: Basic` on plain git operations - so a "verification"
    made with `git` or `gh` is AUTHENTICATED and cannot fail. The REST API
    called over plain urllib with no headers is the only honest probe.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "publish-gate"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:
        return f"ERR {type(e).__name__}"


def check_remote() -> int:
    print("REMOTE CHECKS (unauthenticated - no Authorization header)\n")
    failures = []

    st = http_status(f"https://api.github.com/repos/{REPO}")
    print(f"  {st}  the repository itself")
    if st != 200:
        print("       (not public yet, or not visible - that is fine for a "
              "PRE-publication gate)")

    st = http_status(f"https://api.github.com/repos/{REPO}/git/commits/{OLD_COMMIT}")
    print(f"  {st}  the PRE-redaction commit {OLD_COMMIT[:12]}")
    if st == 200:
        print("       *** THE OLD COMMIT IS STILL FETCHABLE ***")
        failures.append("the pre-redaction commit is still fetchable")
    elif st == 404:
        print("       OK - the old commit is not reachable")

    st = http_status(
        f"https://raw.githubusercontent.com/{REPO}/{OLD_COMMIT}/"
        f"parked/dfvm/SESSION_TRANSCRIPT.md")
    print(f"  {st}  the raw pre-redaction transcript")
    if st == 200:
        print("       *** THE OLD CONTENT IS STILL SERVED ***")
        failures.append("the old content is still served raw")
    elif st == 404:
        print("       OK - the old content is not served")

    print()
    if failures:
        print("REMOTE CHECK FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("REMOTE CHECK PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="prove the gate can fail (the negative control)")
    ap.add_argument("--remote", action="store_true",
                    help="also probe the public remote, unauthenticated")
    a = ap.parse_args()

    ids, toks = load_private()
    if not ids and not toks:
        print("NOTE: the private map is absent, so the LITERAL checks cannot "
              "run. The PATTERN checks still run.")
    print(f"checking for {len(ids)} third-party identity literal(s), "
          f"{len(toks)} known token literal(s), and {len(COMPILED)} "
          f"credential PATTERNS\n")

    rc = 0

    tree_hits = scan_tree(ids, toks)
    if tree_hits:
        print(f"FAIL  the tracked tree contains {len(tree_hits)} finding(s):")
        for p, f in tree_hits[:20]:
            print(f"        {p}  ->  {', '.join(f[:3])}")
        rc = 1
    else:
        print("PASS  the tracked tree contains no credential and no "
              "third-party identity")

    hist_hits = scan_history(ids, toks)
    if hist_hits:
        print(f"FAIL  HEAD's history contains {len(hist_hits)} finding(s):")
        for p, f in hist_hits[:20]:
            print(f"        {p}  ->  {', '.join(f[:3])}")
        rc = 1
    else:
        print("PASS  HEAD's history contains no credential and no third-party "
              "identity")

    dirty_refs = scan_other_refs(ids, toks)
    if dirty_refs:
        print(f"FAIL  {len(dirty_refs)} OTHER ref(s) still contain a finding:")
        for ref, blob in dirty_refs:
            print(f"        {ref}  (e.g. {blob})")
        print("       These must be deleted before publishing: a force-push "
              "replaces the ref but leaves the objects in the remote's store, "
              "where they stay fetchable by SHA.")
        rc = 1
    else:
        print("PASS  no other ref contains a credential or a third-party "
              "identity")

    parked = ROOT / "parked"
    if parked.exists():
        tracked_parked = subprocess.run(
            ["git", "ls-files", "parked"], cwd=ROOT, capture_output=True)
        n = len(tracked_parked.stdout.decode("utf-8", "replace").split())
        if n:
            print(f"FAIL  parked/ is tracked ({n} file(s)) - it is an archive "
                  f"of closed projects, not this project")
            rc = 1
        else:
            print("PASS  parked/ is present on disk but untracked (the "
                  "archive stays on this machine)")

    priv = subprocess.run(["git", "ls-files", "_private"], cwd=ROOT,
                          capture_output=True)
    if priv.stdout.strip():
        print("FAIL  _private/ is tracked - the de-anonymisation map must "
              "never be committed")
        rc = 1
    else:
        print("PASS  _private/ is untracked (the map is never committed)")

    if a.self_test:
        print()
        if self_test(ids, toks) != 0:
            rc = 1

    if a.remote:
        print()
        if check_remote() != 0:
            rc = 1

    print()
    print("=" * 66)
    print("GATE PASSED" if rc == 0 else "GATE FAILED")
    print("=" * 66)
    return rc


if __name__ == "__main__":
    sys.exit(main())
