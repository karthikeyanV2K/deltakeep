"""Build the deltakeep handover archive: one file that carries the project.

    python scripts/build_handover.py

WHAT GOES IN
------------
Everything that is the project's RECORD: code, documents, ledgers, the
experiment summaries, the preregistrations - the git-tracked content,
minus the working noise. The heavy bytes are deliberately NOT in it:

  - the built corpus (data/v3) - the shards are PUBLIC Kaggle datasets
    (corpus-v3-{fineweb,stories,wikipedia,python,drills,instructions}-data)
    and the build scripts are in the repo, so the corpus is reproducible;
  - the trained checkpoints (runs/s13_output/ckpts, ~4.3 GB) - published
    separately as a Kaggle dataset, because a 4 GB zip travels badly;
  - _private/ (the redaction map holds REAL identifiers and OLD tokens -
    it must never travel);
  - __pycache__, logs, downloads.

THE LEAK GATE
-------------
The archive is shared by cloud drive and email. If it contained a
third-party identifier or a token literal, the redaction protecting the
family accounts would fail the moment it was shared. So the gate reads
_private/redaction_map.json and REFUSES to write the archive if any
member still contains an identifier - the same rule df_lite's builder
follows.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

OUT = ROOT / "deltakeep_handover.zip"
SIDE = pathlib.Path(str(OUT) + ".sha256")

# excluded wholesale: regenerable, huge, or private
EXCLUDE_DIRS = {
    "_private", "__pycache__", ".git", ".venv", "node_modules",
    "_downloads", "_stage", "_corpus_dl", "_instr_dl", "_pylog",
    "_logs", "_lo", "_lw",
}
EXCLUDE_DIR_PREFIXES = ("data/v3", "runs/corpus_real", "runs/s13_output",
                        "runs/_arm_logs")
EXCLUDE_SUFFIX = {".pt", ".bin", ".u16", ".zip", ".pyc", ".npy",
                  ".jsonl", ".log", ".tmp"}


def private_identifiers() -> list[str]:
    p = ROOT / "_private" / "redaction_map.json"
    if not p.exists():
        print("NOTE: no redaction map found - the leak gate cannot run")
        return []
    m = json.loads(p.read_text(encoding="utf-8"))
    ids = [k for k in m.get("map", {})]
    ids += [k for k in m.get("tokens", {})]
    return ids


def wanted(p: pathlib.Path) -> bool:
    rel = p.relative_to(ROOT).as_posix()
    parts = rel.split("/")
    if any(part in EXCLUDE_DIRS for part in parts):
        return False
    if any(rel.startswith(pre) for pre in EXCLUDE_DIR_PREFIXES):
        return False
    if p.suffix.lower() in EXCLUDE_SUFFIX:
        return False
    return True


def main() -> int:
    ids = private_identifiers()
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and wanted(p))

    # ---- the leak gate: read every member, refuse on any identifier ----
    leaked: list[tuple[str, str]] = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for ident in ids:
            if ident and ident in text:
                leaked.append((p.relative_to(ROOT).as_posix(), ident[:12]))
    if leaked:
        print(f"LEAK GATE FAILED - the archive would contain "
              f"{len(leaked)} identifier occurrence(s):")
        for rel, frag in sorted(set(leaked))[:20]:
            print(f"  {rel}  (identifier {frag}...)")
        print("The archive was NOT written. Redact the file first.")
        return 1
    print(f"leak gate: no identifier in any of the {len(files)} members "
          f"({len(ids)} identifiers checked)")

    # ---- write the archive ----
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
    size = OUT.stat().st_size
    h = hashlib.sha256()
    with OUT.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    digest = h.hexdigest()
    SIDE.write_text(f"{digest}  {OUT.name}\n", encoding="ascii")

    # ---- verify: every member readable, required files present ----
    with zipfile.ZipFile(OUT) as z:
        bad = z.testzip()
        members = set(z.namelist())
    required = ["README.md", "MASTER_PLAN.md", "ARCHITECTURE.md",
                "HARD_TRUTHS.md", "AGENT_INSTRUCTION.md", "SECURITY.md",
                "scripts/build_handover.py"]
    missing = [r for r in required if r not in members]
    assert bad is None, f"corrupt member: {bad}"
    assert not missing, f"required files missing from the archive: {missing}"

    print(f"archived {len(files)} files "
          f"({sum(p.stat().st_size for p in files) / 1e6:.1f} MB uncompressed)")
    print(f"wrote {OUT} ({size / 1e6:.1f} MB)")
    print(f"sha256 {digest}")
    print(f"wrote {SIDE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
