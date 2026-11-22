"""Use one Kaggle account at a time, safely.

WHY THIS EXISTS
---------------
There are four Kaggle accounts on this machine, and the Kaggle CLI (2.2.5)
does NOT give you a way to switch between them by pointing it at a different
config directory. Its token lookup is, in order:

    1. KAGGLE_API_TOKEN      (env var: the token itself OR a path to a file)
    2. ~/.kaggle/access_token
    3. ~/.kaggle/access_token.txt

so an "isolated config dir" probe silently authenticates as the DEFAULT
account every single time. That mistake was made once in this project and it
produced a false claim in a preregistration that later had to be retracted
(see df_lite/KAGGLE_ACCOUNTS.md). The only reliable isolation is to set
KAGGLE_API_TOKEN explicitly, per command.

WHAT THIS DOES
--------------
    python scripts/kag.py accounts
        list the four accounts: username, GPU quota, owners

    python scripts/kag.py quota
        the quota of every account, one after another

    python scripts/kag.py <account> <kaggle args...>
        run any Kaggle command as that account, e.g.

            python scripts/kag.py main kernels list
            python scripts/kag.py main kernels push -p kaggle/push_p6
            python scripts/kag.py acc1 kernels list

Account names: main (karthikeyanv2k), acc1 (family-acc1),
acc3 (family-acc3), acc4 (family-acc4).

THE RULE THIS ENFORCES
-----------------------
Three of the four accounts belong to family members, and their quota and
data are theirs. Reading is always allowed. WRITING (push, create, delete,
update, submit) to a family account requires --i-have-permission, because
using someone's account for someone else's project is their decision, not a
technicality. The main project account has no such gate.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE", str(Path.home())))
KD = HOME / ".kaggle"

# alias -> (token file, username, owner)
ACCOUNTS: dict[str, tuple[str, str, str]] = {
    "main": ("access_token", "karthikeyanv2k", "the author (project owner)"),
    "karthikeyanv2k": ("access_token", "karthikeyanv2k", "the author (project owner)"),
    "acc1": ("access_token.acc1", "family-acc1", "a family member"),
    "family-acc1": ("access_token.acc1", "family-acc1", "a family member"),
    "acc3": ("access_token.acc3", "family-acc3", "a family member"),
    "family-acc3": ("access_token.acc3", "family-acc3", "a family member"),
    "acc4": ("access_token.acc4", "family-acc4", "a family member"),
    "family-acc4": ("access_token.acc4", "family-acc4", "a family member"),
}

# the four DISTINCT accounts, in the order the audit lists them
DISTINCT = ["main", "acc1", "acc3", "acc4"]

# commands that CHANGE something on the account. "download" is a read and is
# deliberately not in this list.
WRITE_WORDS = {"push", "create", "delete", "update", "submit", "init",
               "upload"}


def token_path(alias: str) -> Path:
    if alias not in ACCOUNTS:
        raise SystemExit(f"unknown account '{alias}'. Known: "
                         f"{', '.join(sorted(set(ACCOUNTS)))}")
    p = KD / ACCOUNTS[alias][0]
    if not p.exists():
        raise SystemExit(f"token file missing: {p}")
    return p


def run_as(alias: str, args: list[str], check: bool = True) -> int:
    """Run `python -m kaggle <args>` as the given account."""
    env = dict(os.environ)
    # the PATH to the token file, never the token string itself: the token
    # then appears neither in the environment dump nor in the shell history
    env["KAGGLE_API_TOKEN"] = str(token_path(alias))
    env.pop("KAGGLE_CONFIG_DIR", None)
    env.pop("KAGGLE_KEY", None)
    env.pop("KAGGLE_USERNAME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "kaggle"] + args
    p = subprocess.run(cmd, env=env)
    if check and p.returncode != 0:
        print(f"\n(command exited {p.returncode})", file=sys.stderr)
    return p.returncode


def username_of(alias: str) -> str:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = str(token_path(alias))
    env.pop("KAGGLE_CONFIG_DIR", None)
    p = subprocess.run([sys.executable, "-m", "kaggle", "config", "view"],
                       env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"username:\s*(\S+)", p.stdout or "")
    return m.group(1) if m else "?"


def quota_of(alias: str) -> str:
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = str(token_path(alias))
    env.pop("KAGGLE_CONFIG_DIR", None)
    p = subprocess.run([sys.executable, "-m", "kaggle", "quota"], env=env,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        return "?"
    for line in (p.stdout or "").splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            parts = s.split()
            return f"{parts[1]} used / {parts[2]} left of {parts[3]}"
    return "?"


def main() -> None:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("args", nargs=argparse.REMAINDER,
                    help="the account and the Kaggle command")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="required for WRITE commands on a family account")
    known = ap.add_argument_group("sub-commands")
    known.add_argument("--accounts", action="store_true",
                       help="list the four accounts and their quota")
    known.add_argument("--quota", action="store_true",
                       help="the quota of every account")
    args = ap.parse_args()

    if args.accounts:
        print(f"{'alias':7s} {'username':22s} {'GPU quota':28s} owner")
        print("-" * 86)
        for a in DISTINCT:
            file, user, owner = ACCOUNTS[a]
            print(f"{a:7s} {username_of(a):22s} {quota_of(a):28s} {owner}")
            print(f"        token file: {KD / file}")
        print("\nUse one account per command:")
        print("  python scripts/kag.py main kernels list")
        print("  python scripts/kag.py acc1 kernels list")
        return

    if args.quota:
        for a in DISTINCT:
            print(f"{a:7s} {ACCOUNTS[a][1]:22s} {quota_of(a)}")
        return

    rest = [a for a in args.args if a != "--"]
    # argparse.REMAINDER swallows anything after the first positional, so a
    # trailing --i-have-permission ends up INSIDE rest. Strip it here.
    permission = args.i_have_permission or ("--i-have-permission" in rest)
    rest = [a for a in rest if a != "--i-have-permission"]
    if not rest:
        ap.error("give an account and a command, e.g. "
                 "`python scripts/kag.py main kernels list`")
    alias, cmd = rest[0], rest[1:]
    if alias not in ACCOUNTS:
        raise SystemExit(f"unknown account '{alias}'. Known: "
                         f"{', '.join(DISTINCT)} (or the full usernames)")
    if not cmd:
        raise SystemExit("no Kaggle command given")

    is_write = any(c.lower() in WRITE_WORDS for c in cmd)
    owner = ACCOUNTS[alias][2]
    if is_write and owner != "the author (project owner)":
        if not permission:
            raise SystemExit(
                f"'{alias}' is {ACCOUNTS[alias][1]}, which belongs to {owner}.\n"
                f"Writing to it with someone else's project is their owner's\n"
                f"decision. If they have agreed, re-run with "
                f"--i-have-permission.\n"
                f"(reading is always allowed)")
        print(f"NOTE: acting as {ACCOUNTS[alias][1]} ({owner}) with "
              f"explicit permission.")

    # The banner goes to stdout: on Windows, PowerShell renders anything on
    # stderr as a red error message, which would make a successful command
    # look like a failure to whoever inherits this.
    print(f"[kag] account {alias} ({ACCOUNTS[alias][1]}) "
          f"token={KD / ACCOUNTS[alias][0]}")
    sys.exit(run_as(alias, cmd))


if __name__ == "__main__":
    main()