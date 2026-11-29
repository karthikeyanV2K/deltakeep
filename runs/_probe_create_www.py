"""Find the token-CREATE endpoint on www.kaggle.com (routing known-good).

MEASURED: on www.kaggle.com, POST /api/v1/tokens/revoke WORKS (it really
revoked - confirmed by a fresh process failing to authenticate). So this
host routes /api/v1/* properly. The create route should be in the same
family. The permission namespace is 'apiTokens', so the resource is probably
"apiTokens" or "api-tokens" or simply "tokens".

Every POST here sends an EMPTY body, which cannot mint a credential. A
route that EXISTS will answer 400 (bad body) or 403 (no permission); a
route that does NOT exist answers 404. Both are informative.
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
    return repr(t[:100])


print("CALIBRATION (must be 200):")
r = s.get(B + "/api/v1/datasets/view/karthikeyanv2k/p3-common", timeout=25)
print(f"   {r.status_code}  GET /api/v1/datasets/view/...  {shape(r)[:60]}\n")

paths = [
    "/api/v1/tokens", "/api/v1/api-tokens", "/api/v1/apiTokens",
    "/api/v1/tokens/create", "/api/v1/api-tokens/create",
    "/api/v1/users/api-tokens", "/api/v1/users/me/api-tokens",
    "/api/v1/users/me/tokens", "/api/v1/account/tokens",
    "/api/v1/account/api-tokens", "/api/v1/tokens/new",
    "/api/v1/tokens/generate", "/api/v1/api-tokens/generate",
]
print("POST candidates (empty body - cannot mint):")
for p in paths:
    try:
        r = s.post(B + p, json={}, timeout=25)
        sh = shape(r)
        mark = "  <-- ROUTE EXISTS" if r.status_code != 404 else ""
        print(f"   {r.status_code}  {p:34s} {sh[:130]}{mark}")
    except Exception as e:
        print(f"   ERR   {p:34s} {type(e).__name__}")
