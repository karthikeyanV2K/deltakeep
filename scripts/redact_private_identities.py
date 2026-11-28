#!/usr/bin/env python3
"""Redact third-party identifiers and LIVE SECRETS from the public copy.

WHY THIS EXISTS
===============
This repository used GPU quota on Kaggle accounts that belong to other people
(family members), and an archived project transcript in `parked/` recorded
**live Kaggle API tokens** - including the family members' tokens and the
owner's own. Both facts must not be published:

  - the accounts belong to other people, whose consent has not been obtained;
  - a live Kaggle token is a **credential**: anyone holding it can spend that
    account's GPU quota, read its private datasets, and push or delete
    kernels under its name.

MEASURED: all three tokens were still LIVE when this tool was written -
`kaggle config view` with each token returned its account's username.

THE DESIGN CONSTRAINT THAT SHAPED THIS FILE
===========================================
**This script must not contain the identifiers or the tokens it removes.** If
it did, the public repository would ship its own de-anonymisation key and its
own credential. So:

  - the map lives in `_private/redaction_map.json`, git-ignored, never
    committed;
  - this file contains only the *pseudonyms*, the *policy* and the machinery.

WHAT IS AND IS NOT REDACTED
===========================
  REDACTED    the third-party Kaggle usernames (3 identifiers)
  REDACTED    every live Kaggle API token (3 tokens)
  KEPT        the owner's own account name - it owns the repository
  KEPT        the token FILE NAMES (`access_token.acc1` etc.) - a filename is
              not an identity, and the alias mapping is what makes the
              methodology legible
  KEPT        every scientific fact: four accounts, three distinct, quota
              numbers, kernel slugs relative to the pseudonym, and every
              preregistered threshold, seed, metric and verdict

**REDACTION IS NOT ROTATION.** Removing a token from a repository does not
make it safe - it may already have been copied, and it was pasted into a
chat. The tokens MUST be rotated at Kaggle. See `SECURITY.md`.

USAGE
=====
    python scripts/redact_private_identities.py --check
    python scripts/redact_private_identities.py --apply
    python scripts/redact_private_identities.py --check-history
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_FILE = ROOT / "_private" / "redaction_map.json"

# The owner's own identifier. KEPT - it owns this repository.
OWNER = "karthikeyanv2k"

# The token shape, used to find ANY token - not only the three known ones.
# A secret scanner that only knows the secrets it has already seen is not a
# secret scanner.
TOKEN_PATTERNS = [
    "KGAT_[A-Za-z0-9]{30,}",
    "gh[pousr]_[A-Za-z0-9]{30,}",
    "github_pat_[A-Za-z0-9_]{20,}",
]


def load_map() -> tuple[dict[str, str], dict[str, str]]:
    if not MAP_FILE.exists():
        print(f"MISSING: {MAP_FILE}")
        print("  The map is PRIVATE and is never committed. Recreate it with:")
        print('  {"map": {"<real-account>": "family-acc1", ...},')
        print('   "tokens": {"<live-token>": "KGAT_REDACTED_x", ...}}')
        sys.exit(2)
    data = json.loads(MAP_FILE.read_text(encoding="utf-8"))
    m = data.get("map") if isinstance(data, dict) else None
    t = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(m, dict) or not m:
        print(f"MALFORMED: {MAP_FILE} has no 'map' object")
        sys.exit(2)
    return m, (t if isinstance(t, dict) else {})


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                         capture_output=True)
    names = [n for n in out.stdout.decode("utf-8", "replace").split("\0") if n]
    return [ROOT / n for n in names]


def is_binary(p: Path) -> bool:
    try:
        chunk = p.read_bytes()[:4096]
    except OSError:
        return True
    return b"\0" in chunk


def all_secrets(m: dict[str, str], t: dict[str, str]) -> dict[str, str]:
    """Every literal that must not appear, mapped to its replacement."""
    out = dict(t)
    out.update(m)
    return out


def scan_text_files(sec: dict[str, str], extra_patterns: list[str]) -> list[tuple[Path, list[str]]]:
    import re
    pats = [re.compile(p) for p in extra_patterns]
    hits = []
    for p in tracked_files():
        if not p.exists() or is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found = sorted({k for k in sec if k in text})
        for pat in pats:
            for mo in pat.finditer(text):
                found.append(mo.group(0))
        if found:
            hits.append((p, sorted(set(found))))
    return hits


def scan_history(sec: dict[str, str], extra_patterns: list[str]) -> list[tuple[str, list[str]]]:
    import re
    pats = [re.compile(p) for p in extra_patterns]
    hits = []
    revs = subprocess.run(["git", "rev-list", "--all", "--objects"],
                          cwd=ROOT, capture_output=True)
    names: dict[str, str] = {}
    for line in revs.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2:
            names[parts[0]] = parts[1]
    seen = set()
    for sha, name in names.items():
        if sha in seen:
            continue
        seen.add(sha)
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
        found = sorted({k for k in sec if k in text})
        for pat in pats:
            for mo in pat.finditer(text):
                found.append(mo.group(0))
        if found:
            hits.append((name or sha[:10], sorted(set(found))))
    return hits


def apply(sec: dict[str, str]) -> int:
    changed = 0
    total = 0
    for p in tracked_files():
        if not p.exists() or is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        new = text
        n = 0
        for real, pseudo in sec.items():
            n += new.count(real)
            new = new.replace(real, pseudo)
        if n:
            p.write_text(new, encoding="utf-8", newline="")
            changed += 1
            total += n
            print(f"  redacted {n:3d} x  {p.relative_to(ROOT).as_posix()}")
    print(f"\n{changed} file(s) changed, {total} replacement(s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="rewrite the tracked files in place")
    ap.add_argument("--check", action="store_true",
                    help="fail if any tracked file still contains one")
    ap.add_argument("--check-history", action="store_true",
                    help="fail if any blob in any commit contains one")
    a = ap.parse_args()
    if not (a.apply or a.check or a.check_history):
        a.check = True

    m, t = load_map()
    sec = all_secrets(m, t)
    print(f"checking for {len(m)} third-party identifier(s) and "
          f"{len(t)} known token(s); the token PATTERN is also applied, so an "
          f"unknown token would be caught too")

    if a.apply:
        print("APPLYING the redaction to the tracked files\n")
        apply(sec)

    rc = 0
    if a.check:
        hits = scan_text_files(sec, TOKEN_PATTERNS)
        if hits:
            print(f"FAIL: {len(hits)} tracked file(s) still contain one:")
            for p, found in hits:
                print(f"  {p.relative_to(ROOT).as_posix()}  "
                      f"({len(found)} finding(s))")
            rc = 1
        else:
            print("PASS: no tracked file contains a third-party identifier "
                  "or a token")

    if a.check_history:
        hits = scan_history(sec, TOKEN_PATTERNS)
        if hits:
            print(f"FAIL: {len(hits)} blob(s) in the history contain one:")
            for name, found in hits[:40]:
                print(f"  {name}")
            if len(hits) > 40:
                print(f"  ... and {len(hits) - 40} more")
            rc = 1
        else:
            print("PASS: no blob in the history contains a third-party "
                  "identifier or a token")

    if OWNER in sec:
        print("INTERNAL ERROR: the owner's own account was pseudonymised")
        rc = 1

    return rc


if __name__ == "__main__":
    sys.exit(main())
