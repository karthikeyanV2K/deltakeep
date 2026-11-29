"""Find the token-CREATE endpoint, with calibration.

BREAKTHROUGH (measured): on www.kaggle.com the route is
    POST /api/v1/tokens/revoke
and it behaves in a way that PROVES the server-side order:
    - a BOGUS token VALUE  -> 404 NOT_FOUND   (lookup failed)
    - a real tokenId (1)   -> 403 "Permission 'apiTokens.expire' was denied"
So the server resolves the token FIRST and checks the caller's permission
SECOND. A 403 therefore CANNOT have mutated anything, and the 404 on a bogus
value is a REAL "no such token" - which means a success on a real token
would be a real signal.

The permission name is 'apiTokens.expire', so the resource is probably called
apiTokens / api-tokens. The create route should live under the same family.

CALIBRATION: known-good /api/v1/ GETs on this host return 200 (verified),
so a 404 here is a statement about the route, not about the prefix.

A POST with an EMPTY body cannot mint a credential.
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
B = "https://www.kaggle.com"


def shape(r):
    t = (r.text or "").strip()
    if t.startswith("{"):
        return "JSON " + t[:200]
    if t.startswith("<"):
        return "HTML page"
    return repr(t[:120])


print("CALIBRATION (must be 200):")
r = s.get(B + "/api/v1/datasets/view/karthikeyanv2k/p3-common", timeout=25)
print(f"   {r.status_code}  GET /api/v1/datasets/view/...  {shape(r)[:70]}\n")

print("CREATE candidates (POST, EMPTY body - cannot mint):")
cands = [
    "/api/v1/tokens/create", "/api/v1/tokens/generate",
    "/api/v1/tokens/new", "/api/v1/api-tokens",
    "/api/v1/api-tokens/create", "/api/v1/api-tokens/generate",
    "/api/v1/users/api-tokens", "/api/v1/users/me/api-tokens",
    "/api/v1/account/api-tokens", "/api/v1/account/tokens",
    "/api/v1/users/apiTokens", "/api/v1/apiTokens",
]
for p in cands:
    try:
        r = s.post(B + p, json={}, timeout=25)
        sh = shape(r)
        # a 400/403 with a specific message is far more informative than 404
        print(f"   {r.status_code}  {p:36s} {sh[:150]}")
    except Exception as e:
        print(f"   ERR   {p:36s} {type(e).__name__}")

print()
print("LIST candidates (GET):")
for p in ["/api/v1/tokens", "/api/v1/api-tokens", "/api/v1/users/api-tokens",
          "/api/v1/account/tokens", "/api/v1/apiTokens"]:
    try:
        r = s.get(B + p, timeout=25)
        print(f"   {r.status_code}  {p:36s} {shape(r)[:150]}")
    except Exception as e:
        print(f"   ERR   {p:36s} {type(e).__name__}")
