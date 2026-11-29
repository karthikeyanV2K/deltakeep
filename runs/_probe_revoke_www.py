"""Locate the revoke route on the www host, WITH a negative control.

Measured so far:
  * api.kaggle.com/api/v1/*  -> bare 400 for EVERYTHING, including a
    nonsense path. So a 400 there is a catch-all and proves nothing.
  * api.kaggle.com/v1/*      -> structured JSON 404. These DO route, but
    no plausible service/method name matched.
The web UI lives on www.kaggle.com and uses /api/i/* and /api/v1/* against
that host, so the route is probably there.

A BOGUS token value is used throughout: a token that does not exist cannot
be revoked, so even a working route is harmless here.
"""
import os
import pathlib
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()
http = client._http_client
http._init_session()
s = http._session

BOGUS = "KGAT_" + "0" * 32
BASE = "https://www.kaggle.com"


def post(path, body):
    try:
        r = s.post(BASE + path, json=body, timeout=25)
        return r.status_code, (r.text or "")[:200].replace("\n", " ")
    except Exception as e:
        return "ERR", f"{type(e).__name__}"


print("CONTROL (must be distinguishable from a real route):")
c, b = post("/api/v1/nonsensePathThatCannotExist98765", {})
print(f"  {c}  /api/v1/nonsensePathThatCannotExist98765   {b[:90]}")
print()

print("REVOKE candidates (www host):")
cands = [
    "/api/v1/tokens/revoke", "/api/i/tokens/revoke",
    "/api/v1/account/tokens/revoke", "/api/i/account/tokens/revoke",
    "/api/v1/users/tokens/revoke",
]
for p in cands:
    c, b = post(p, {"token": BOGUS, "reason": "probe"})
    print(f"  {c}  {p:36s} {b[:90]}")
print()

print("CREATE candidates (www host):")
for p in ["/api/v1/tokens/create", "/api/i/tokens/create",
          "/api/v1/tokens/generate", "/api/i/tokens/generate",
          "/api/v1/account/tokens", "/api/i/account/tokens"]:
    c, b = post(p, {})
    print(f"  {c}  {p:36s} {b[:90]}")
print()

print("GET /api/i/tokens (list):")
try:
    r = s.get(BASE + "/api/i/tokens", timeout=25)
    print(f"  {r.status_code}  {(r.text or '')[:250]}")
except Exception as e:
    print("  ERR", e)
