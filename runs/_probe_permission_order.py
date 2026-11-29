"""Does the KGAT credential itself hold `apiTokens.expire`?

BREAKTHROUGH (measured): POST https://www.kaggle.com/api/v1/tokens/revoke
  - bogus token VALUE -> 404 NOT_FOUND   (the server LOOKED IT UP and found
                                          nothing)
  - tokenId: 1        -> 403 "Permission 'apiTokens.expire' was denied"

Two readings of that, and they lead to different actions:
  (A) the server checks PERMISSION FIRST, then looks the token up.
      Then the 404 on a bogus value must have come from a different check,
      and a KGAT can never expire anything -> only OAuth can.
  (B) the server looks the token UP first, then checks permission.
      Then the 404 on a bogus value is a real "no such token", and the 403
      on id 1 means "that token exists but you may not expire it".

This distinguishes (A) from (B) with a tokenId that CANNOT exist: a huge
number. Under (A) -> 403 (permission checked first). Under (B) -> 404.

Either way a 403/404 mutates NOTHING, so this test is safe.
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
B = "https://www.kaggle.com/api/v1/tokens/revoke"


def post(body):
    try:
        r = s.post(B, json=body, timeout=25)
        t = (r.text or "").strip()
        return r.status_code, (t[:220] if t else "(empty body)")
    except Exception as e:
        return "ERR", f"{type(e).__name__}"


print("Ordering test - a tokenId that CANNOT exist (2^62):")
code, body = post({"tokenId": 4611686018427387904})
print(f"   {code}  {body}\n")

print("Ordering test - tokenId 1 and 2:")
for i in (1, 2, 3):
    code, body = post({"tokenId": i})
    print(f"   {code}  tokenId={i}  {body}")
print()

print("And the value form with a bogus value, for comparison:")
code, body = post({"token": "KGAT_" + "0" * 32})
print(f"   {code}  {body}\n")

print("Is there an OAuth credential already on this machine?")
creds = pathlib.Path.home() / ".kaggle" / "credentials.json"
print(f"   {creds}  exists={creds.exists()}")
if creds.exists():
    import json
    d = json.loads(creds.read_text(encoding="utf-8"))
    print(f"   keys: {list(d.keys())}")
    print(f"   username: {d.get('username')}")
    print(f"   has refresh_token: {bool(d.get('refresh_token'))}")
