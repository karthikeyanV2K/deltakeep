"""Read-only probe: do the pretrain checkpoint datasets exist?

The pipeline runner refuses to start the SFT arm until
`karthikeyanv2k/dk-pretrain-s13-ckpt` exists. All three pretrain kernels
report COMPLETE, so if that dataset is missing, the runner will wait for
ever and the SFT arm will never start. This checks every dataset on the
owner and says which one is missing.

Read-only. No writes.
"""
import json
import os
import pathlib
import urllib.request

tok = (pathlib.Path.home() / ".kaggle" / "access_token").read_text(
    encoding="utf-8").strip()


def get(url):
    req = urllib.request.Request(
        url, headers={"Authorization": "Bearer " + tok, "User-Agent": "probe"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=40).read().decode())
    except Exception as e:
        return {"__err__": f"{type(e).__name__}: {str(e)[:100]}"}


OWNER = "karthikeyanv2k"
WANTED = ["dk-pretrain-s13-ckpt", "dk-pretrain-s7331-ckpt",
          "dk-pretrain-seat-ckpt", "dk-sft-ckpt"]

print("=== the datasets the runner waits for ===")
for d in WANTED:
    j = get(f"https://www.kaggle.com/api/v1/datasets/view/{OWNER}/{d}")
    if "__err__" in j:
        print(f"  {d:26s} {j['__err__']}")
    else:
        print(f"  {d:26s} totalBytes={j.get('totalBytesNullable')}"
              f"  title={j.get('titleNullable')!r}")

print()
print("=== every dataset on the owner ===")
j = get(f"https://www.kaggle.com/api/v1/datasets/list?owner={OWNER}")
if isinstance(j, list):
    for d in j:
        ref = d.get("refNullable") or d.get("ref") or "?"
        size = d.get("totalBytesNullable") or 0
        print(f"  {ref:46s} {size:>13,} B")
else:
    print(j)
