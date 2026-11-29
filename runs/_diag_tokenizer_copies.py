"""Are the six tokenizer-32k.json copies byte-identical, and which are needed?

MEASURED: six tracked copies of tokenizer-32k.json at 22,607,113 bytes each
= 135 MB of a 15 MB repository. They look identical (same sha256 prefix
F88AC0A984F0CA80) but that was measured with a truncated hash. This checks
the FULL hash.

It also reports which paths reference each copy, so the deduplication does
not break a pipeline that reads one of them by path.
"""
import hashlib
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
copies = sorted(ROOT.rglob("tokenizer-32k.json"))

print(f"{len(copies)} copies found:\n")
digests = {}
for p in copies:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    digests.setdefault(h, []).append(p.relative_to(ROOT).as_posix())
    print(f"  {h[:16]}  {p.relative_to(ROOT).as_posix()}")

print()
if len(digests) == 1:
    print("ALL BYTE-IDENTICAL - one hash:", list(digests)[0])
else:
    print(f"{len(digests)} DISTINCT variants:")
    for h, ps in digests.items():
        print(f"  {h[:16]}: {len(ps)} file(s)")

print()
print("Which tracked files reference each copy?")
tracked = set()
import subprocess
out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True)
tracked = set(out.stdout.decode("utf-8", "replace").splitlines())

for h, ps in digests.items():
    for target in ps:
        stem = target.split("/")[-1]
        parent = "/".join(target.split("/")[:-1])
        pat = re.compile(re.escape(stem) + ("|" + re.escape(parent) if parent else ""))
        refs = []
        for t in sorted(tracked):
            if t == target:
                continue
            try:
                txt = (ROOT / t).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if pat.search(txt):
                refs.append(t)
        print(f"  {target}")
        print(f"      referenced by {len(refs)} tracked file(s): "
              f"{refs[:8] if refs else 'NONE'}")
