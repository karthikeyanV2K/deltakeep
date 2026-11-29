"""Locate the REAL revoke route.

MEASURED (negative control): a nonsense path under `/api/v1/` returns a bare
400, so a 400 there means NOTHING - it is a catch-all. Paths under `/v1/`
return structured JSON errors, so those DO route.

So the revoke method is a service-style route: `/v1/<Service>/<Method>`.
This probes the plausible service/method names. The token value used is
BOGUS, so even a successful route cannot revoke anything real.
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

services = ["users.AccountService", "AccountService", "UsersService",
            "TokenService", "TokensService", "ApiTokenService",
            "users.TokenService", "AuthService", "SecurityService"]
methods = ["ExpireApiToken", "RevokeToken", "RevokeApiToken",
           "ExpireToken", "CreateApiToken", "CreateToken", "GenerateApiToken"]

print("service-style routes under /v1/ (JSON errors => these DO route)\n")
hits = []
for svc in services:
    for m in methods:
        url = f"https://api.kaggle.com/v1/{svc}/{m}"
        try:
            r = s.post(url, json={"token": BOGUS, "reason": "probe"},
                       timeout=20)
            code = r.status_code
            body = (r.text or "")[:150].replace("\n", " ")
        except Exception as e:
            code, body = "ERR", type(e).__name__
        if code not in (404,):
            hits.append((url, code, body))
            print(f"  *** {code}  /v1/{svc}/{m}")
            print(f"        {body}")
print()
if not hits:
    print("  every candidate returned 404 -> no service-style revoke route")
    print("  is reachable with this credential.")

print()
print("The OAuth credential endpoint (this one IS known to exist):")
try:
    r = s.post("https://api.kaggle.com/v1/security.OAuthService/IntrospectToken",
               json={"token": BOGUS}, timeout=20)
    print(f"  {r.status_code}  {(r.text or '')[:200]}")
except Exception as e:
    print("  ERR", e)
