"""Download the REAL training corpus - the one the model actually saw.

WHY THIS FILE EXISTS
====================
`data/v3` on this machine was REBUILT with a different tokenizer after the
corpus was published to Kaggle:

    Kaggle  corpus-v3-*-data/tokenizer-32k-digit.json   sha 73472b5c...  2,251,219 B
    local   data/v3/tokenizer-32k-digit.json            sha 80dcf7e3...  2,256,279 B
    local   data/kaggle-line/tokenizer-32k.json         sha f88ac0a9...  2,260,713 B

Three different tokenizers. The kernels read the tokenizer FROM the dataset
(the s13 log: "tokenizer: /kaggle/input/corpus-v3-python-data/
tokenizer-32k-digit.json"), so the model learned the KAGGLE id space.

A probe that feeds the LOCAL ids is measuring a different function. That
is what made the first probe report a uniform ~10.07-nat loss on four of
five sources (which cannot be reconciled with the checkpoint's own 6.1354
training loss - solving for the missing `python` source gives -28 nats) and
NaN on three slices. Those were ARTEFACTS OF THE WRONG IDS, not model
instability. The lesson is the project's own: a fix not proved against the
real artefact is not a fix; and a diagnostic that is not pointed at the real
artefact does not measure the thing it names.

So: fetch the published corpus and probe THAT.

Usage:
    python runs/_fetch_real_corpus.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEST = ROOT / "runs" / "corpus_real"
OWNER = "karthikeyanv2k"
SOURCES = ["fineweb", "wikipedia", "stories", "python", "drills", "instructions"]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(slug: str) -> list[dict]:
    r = subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "files", slug,
         "--format", "json"], capture_output=True)
    txt = (r.stdout or b"").decode("utf-8", "replace")
    i = txt.find("[")
    if i < 0:
        raise RuntimeError(f"could not parse the file list for {slug}: "
                           f"{txt[:300]}")
    return json.loads(txt[i:txt.rfind("]") + 1])


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = []
    for src in SOURCES:
        slug = f"{OWNER}/corpus-v3-{src}-data"
        print("=" * 76)
        print(slug)
        print("=" * 76)
        files = list_files(slug)
        for f in files:
            name = f.get("name", "")
            if not name.endswith("_u16.bin"):
                continue
            size = f.get("totalBytes") or f.get("size") or 0
            out = DEST / name
            if out.exists() and out.stat().st_size == size:
                print(f"  have {name} ({size/1e6:.1f} MB) - skipping")
            else:
                print(f"  downloading {name} ({size/1e6:.1f} MB) ...", flush=True)
                r = subprocess.run(
                    [sys.executable, "-m", "kaggle", "datasets", "download",
                     slug, "-f", name, "-p", str(DEST), "--unzip"],
                    capture_output=True)
                if r.returncode != 0:
                    print("    FAILED:", (r.stdout or b"").decode("utf-8", "replace")[-300:])
                    continue
            got = out.stat().st_size if out.exists() else -1
            ok = (got == size)
            h = sha256(out) if out.exists() else "MISSING"
            print(f"    {'OK ' if ok else 'SIZE MISMATCH'} {name}: {got} B  "
                  f"sha256 {h}")
            manifest.append({"source": src, "slug": slug, "file": name,
                             "expected_bytes": size, "actual_bytes": got,
                             "sha256": h, "size_ok": ok})
        # the tokenizer: the ONE the kernels actually used
        tok = DEST / "tokenizer-32k-digit.json"
        if not tok.exists():
            r = subprocess.run(
                [sys.executable, "-m", "kaggle", "datasets", "download",
                 slug, "-f", "tokenizer-32k-digit.json", "-p", str(DEST),
                 "--unzip"], capture_output=True)
        if tok.exists():
            print(f"  tokenizer sha256 {sha256(tok)}  {tok.stat().st_size} B")

    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                         encoding="utf-8")
    bad = [m for m in manifest if not m["size_ok"]]
    print()
    print(f"{len(manifest)} files, {len(bad)} size mismatches")
    print(f"wrote {DEST / 'manifest.json'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
