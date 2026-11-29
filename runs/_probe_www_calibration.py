"""Decisive calibration on the www host.

MEASURED: on www.kaggle.com, POST /api/v1/tokens/revoke returned a JSON 404
while a nonsense path returned an HTML 404 page. Different error SHAPES on
the same host suggests the API prefix routes and the JSON one is the API's
own "no such resource". But that is an inference, not a proof.

This establishes the control properly: hit KNOWN-GOOD /api/v1/ paths on the
same host. If they return 200, the prefix works and the JSON 404 on
tokens/revoke is meaningful. If they also 404, the prefix is wrong and the
whole line of probing is worthless.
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
        return "JSON " + t[:120]
    if t.startswith("<"):
        return "HTML page"
    return repr(t[:100])


print("KNOWN-GOOD /api/v1/ GETs on www.kaggle.com:")
for p in ["/api/v1/datasets/list/karthikeyanv2k/p3-common",
          "/api/v1/datasets/view/karthikeyanv2k/p3-common",
          "/api/v1/datasets/list",
          "/api/v1/kernels/list/karthikeyanv2k/p6-anti-repetition-penalty"]:
    try:
        r = s.get(B + p, timeout=25)
        print(f"   {r.status_code}  {p[:58]}")
        print(f"        {shape(r)}")
    except Exception as e:
        print(f"   ERR  {p[:58]}  {type(e).__name__}")

print()
print("The revoke route, same host, same auth:")
for meth, p, body in [
    ("POST", "/api/v1/tokens/revoke", {"token": "KGAT_" + "0"*32}),
    ("GET",  "/api/v1/tokens/revoke", None),
    ("POST", "/api/v1/tokens/revoke", {"tokenId": 1}),
]:
    try:
        if meth == "POST":
            r = s.post(B + p, json=body, timeout=25)
        else:
            r = s.get(B + p, timeout=25)
        print(f"   {r.status_code}  {meth} {p}  body={body}")
        print(f"        {shape(r)}")
    except Exception as e:
        print(f"   ERR  {meth} {p}  {type(e).__name__}")
