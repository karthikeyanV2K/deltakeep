"""CAN a KGAT revoke a token given its VALUE?

WHAT IS ALREADY MEASURED (on https://www.kaggle.com/api/v1/tokens/revoke):
    - a BOGUS token VALUE  -> 404 NOT_FOUND
    - tokenId: 1/2/3      -> 403 "Permission 'apiTokens.expire' was denied"
    - a tokenId > 2^62    -> 400 Invalid request body

The 404-on-bogus-value proves the server READS the value and looks it up.
The question left open: for a token that EXISTS, does the value form then
pass the permission check, or does it fail the same way the id form does?

TWO POSSIBLE OUTCOMES, BOTH SAFE AND BOTH INFORMATIVE:
    200 -> the token IS revoked. That is the desired security outcome for a
           credential that was committed to git and pasted into a chat.
    403 -> the KGAT lacks `apiTokens.expire`. Nothing was changed, and
           rotation can only be done from the web UI.

A 404 for a REAL token would mean the value form wants something else (for
example a different field name) - it would also mean nothing was changed.

SCOPE: this script revokes ONLY the token named on the command line, and it
refuses to touch the project's OWN account unless --include-main is passed.
It prints the OUTCOME and whether the credential still authenticates.

WHY acc3 FIRST: it is one of the two accounts belonging to other people, it
is idle (the whole pipeline runs on the owner's own account), and revoking a
compromised credential is the correct remediation.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAP = json.loads((ROOT / "_private" / "redaction_map.json").read_text(encoding="utf-8"))
LEAKED = MAP["tokens"]          # keys = the REAL token literals

ap = argparse.ArgumentParser()
ap.add_argument("--alias", required=True,
                help="alias of the leaked token: acc3 | acc4 | main")
ap.add_argument("--include-main", action="store_true",
                help="allow touching the project's own account")
ap.add_argument("--token-file", default=None,
                help="read the token to revoke from THIS file instead of the "
                     "alias's own file. Use it to rotate safely: install the "
                     "NEW token in access_token FIRST, then revoke the OLD "
                     "one from a saved copy. The token must still be one of "
                     "the known-leaked tokens - this script can never revoke "
                     "an arbitrary credential.")
a = ap.parse_args()

# The map is keyed by the raw token literal and valued with the REPLACEMENT
# text, so it carries no alias. The alias is derived from the token file
# each literal came from - which is also how the owner identifies them.
TOKEN_FILES = {
    "acc3": "access_token.acc3",
    "acc4": "access_token.acc4",
    "main": "access_token",
    "acc1": "access_token.acc1",
}
FILE_TO_ALIAS = {v: k for k, v in TOKEN_FILES.items()}

# Which leaked literal lives in which token file.
alias_of: dict[str, str] = {}
kdir = pathlib.Path.home() / ".kaggle"
for fname, alias in FILE_TO_ALIAS.items():
    p = kdir / fname
    if not p.exists():
        continue
    val = p.read_text(encoding="utf-8", errors="replace").strip()
    if val in LEAKED:
        alias_of[val] = alias

# alias_of maps the token literal -> alias.
if a.token_file:
    # ROTATION MODE: the token to revoke is in a file of its own, because
    # the alias's own file may already hold its REPLACEMENT (the new token).
    src = pathlib.Path(a.token_file).expanduser()
    if not src.exists():
        print(f"the token file {src} does not exist")
        sys.exit(2)
    token = src.read_text(encoding="utf-8", errors="replace").strip()
    if token not in LEAKED:
        print("REFUSING: that token is not one of the known-leaked tokens. "
              "This script only revokes credentials it has a record of.")
        sys.exit(2)
    origin = next((al for t, al in alias_of.items() if t == token), None)
    if origin is None:
        origin = f"a saved copy of the {a.alias} token"
    print(f"reading the token to revoke from {src}")
    print(f"it is {origin}; the alias's own file may now hold its replacement")
else:
    if a.alias not in set(alias_of.values()):
        print(f"the token file for {a.alias!r} does not hold a leaked token; "
              f"mapped aliases: {sorted(set(alias_of.values()))}")
        sys.exit(2)
    token = next(t for t, al in alias_of.items() if al == a.alias)

if a.alias == "main" and not a.include_main:
    print("REFUSING: the project's own account. Pass --include-main to "
          "override (this token is what the running pipeline uses).")
    sys.exit(2)

os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()
http = client._http_client
http._init_session()
s = http._session

URL = "https://www.kaggle.com/api/v1/tokens/revoke"

print(f"alias={a.alias}  token={token[:14]}...")
print("BEFORE: authenticating with this token...")
r = s.get("https://www.kaggle.com/api/v1/datasets/view/karthikeyanv2k/p3-common",
          timeout=25)
print(f"   -> {r.status_code} (200 means the credential is live)")
print()

print("REVOKE by value:")
try:
    r = s.post(URL, json={"token": token}, timeout=30)
    code = r.status_code
    body = (r.text or "").strip()[:300]
except Exception as e:
    code, body = "ERR", f"{type(e).__name__}: {str(e)[:160]}"
print(f"   -> {code}  {body}")
print()

# THE READ-BACK. The write is only believed if the artefact agrees.
print("AFTER: authenticating with the same token...")
try:
    r = s.get("https://www.kaggle.com/api/v1/datasets/view/karthikeyanv2k/p3-common",
              timeout=25)
    after = r.status_code
except Exception as e:
    after = f"ERR {type(e).__name__}"
print(f"   -> {after}")

if after == 200:
    print()
    print("VERDICT: the token STILL WORKS. The revoke did not take effect.")
elif after in (401, 403):
    print()
    print("VERDICT: the token is DEAD. It no longer authenticates.")
else:
    print()
    print(f"VERDICT: inconclusive from {after}; check the CLI directly.")
