"""ONE COMMAND that says whether the divergence record is still intact.

WHY THIS FILE EXISTS
====================
This project has ~60 separate verification scripts and two public archives.
Each one is correct on its own, and a family member (or a successor picking
this up cold) cannot know which of them to run, or whether the ones they ran
actually said PASS. "Run the tests and look at the output" is not a handover.

So this is the record's front door: one command, one table, one verdict.

    python runs/verify_all.py              # the fast checks (seconds)
    python runs/verify_all.py --deep       # + re-hash the published corpus
    python runs/verify_all.py --git        # + the tree is clean and pushed
    python runs/verify_all.py --self-test  # prove this file can FAIL
THE RULES THIS FILE FOLLOWS (they are the project's own)
=========================================================
1. **A check that cannot fail is not a check.** `--self-test` injects a
   deliberately broken check and proves the runner reports it as FAIL and
   exits non-zero. A verifier that has never been seen to fail is a rubber
   stamp with a nice table.
2. **The summary line is parsed, not the return code.** A shell that closes
   a pipe early makes a working command exit non-zero (the `Select-Object
   -First N` trap that has bitten this project more than once). So each
   check must BOTH exit zero AND print a parsable "N passed, M failed" with
   M = 0. A check whose output cannot be parsed is a FAILURE, not a skip:
   the unknown case is a failure.
3. **The unknown case is a failure.** There is no "skipped" column.
4. **Nothing is written.** Every check here is read-only.

EXIT CODE
=========
0 = every check passed. 1 = at least one check failed.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUMMARY_RE = re.compile(r"(\d+)\s+passed,\s*(\d+)\s+failed", re.IGNORECASE)
FAIL_TOKEN_RE = re.compile(r"\bFAIL\b")


class Check:
    """One named check with a result."""

    def __init__(self, name: str, argv: list[str] | None = None,
                 func=None, deep: bool = False):
        self.name = name
        self.argv = argv
        self.func = func
        self.deep = deep
        self.ok = False
        self.detail = ""


def run(argv: list[str]) -> tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def _summary(rc: int, out: str) -> tuple[bool, str]:
    """A check passes only if it exited zero AND printed a parsable summary
    that says every case passed."""
    if rc != 0:
        return False, f"exit code {rc}"
    hits = SUMMARY_RE.findall(out)
    if not hits:
        return False, "no parsable summary line"
    n_pass, n_fail = int(hits[-1][0]), int(hits[-1][1])
    if n_fail:
        return False, f"{n_fail} FAILED"
    if n_pass == 0:
        return False, "0 passed, 0 failed - a check that cannot fail"
    if FAIL_TOKEN_RE.search(out):
        return False, "the output contains FAIL"
    return True, f"{n_pass} passed, 0 failed"


def check_paramspace() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_diag_dk_paramspace_check.py"])
    return _summary(rc, out)


def check_selftest() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_diag_dk_drift2_selftest.py"])
    return _summary(rc, out)


def check_renderer_selftest() -> tuple[bool, str]:
    """The renderer's fail-safe guards must be able to FAIL.

    The next-step probe's FIRST run failed its cross-artefact gate at all
    three checkpoints. The renderer has two guards that must then refuse
    to print that run's arm numbers. A guard that has never been seen to
    fail is unchecked - so this feeds the renderer the PRESERVED failed
    artefact and asserts that none of its numbers can be read as a result.
    """
    rc, out = run([sys.executable, "runs/_render_drift2_selftest.py"])
    return _summary(rc, out)


def check_doc_matches_artefact() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_render_drift2_table.py", "--check"])
    ok = rc == 0 and "OK:" in out
    line = next((l for l in out.splitlines() if l.startswith("OK:")), "")
    if not ok:
        line = next((l for l in out.splitlines()
                     if "MISMATCH" in l), f"exit code {rc}")
    return ok, (line.strip() or f"exit code {rc}")


def check_claims() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_verify_drift2_claims.py"])
    return _summary(rc, out)


def check_artifact_is_full_run() -> tuple[bool, str]:
    """The numbers in the write-up must come from a FULL run.

    The corrected probe has a short mode (`--quick`) that is convenient for
    iteration and that CAN HIDE A DEFECT - two of the five defects were only
    visible in the full run. A document rendered from a quick run is a
    document that quotes numbers nobody should believe.

    So the artefact itself carries a staleness marker, and this check reads
    it. (This is the same idea as the `leak_probe_windows` marker on the
    corpus manifests: a field that says how much the artefact deserves to
    be trusted.)
    """
    p = ROOT / "runs" / "dk_drift2.json"
    if not p.exists():
        return False, "runs/dk_drift2.json is missing"
    j = json.loads(p.read_text(encoding="utf-8"))
    quick = j.get("quick")
    if quick is None:
        return False, "the artefact does not record whether it was a quick run"
    if quick:
        return False, "the artefact is from the SHORT mode - do not quote it"
    # and the three checkpoints must all be present
    want = {"step_1000.pt", "step_1250.pt", "step_1500.pt"}
    measured = set(j.get("d0_validation", {}))
    if measured != want:
        return False, (f"the artefact measured {sorted(measured)}, "
                       f"expected {sorted(want)}")
    # the artefact must SAY which checkpoints it used. An empty field in an
    # artefact is a trap: a reader sees `{}` and can conclude "no
    # checkpoints were used" while the write-up quotes three.
    recorded = set(j.get("checkpoints") or {})
    if recorded != want:
        return False, (f"the artefact's `checkpoints` field is {sorted(recorded)}"
                       " - it must name the three checkpoints it used")
    # and it must be tied to the code that produced it - not just "some
    # hash is present", but "the hash is THIS file's hash". Otherwise the
    # field is decoration: it would still pass after the probe was edited.
    want = j.get("probe_sha256")
    if not want:
        return False, "the artefact does not record the probe's sha256"
    probe = ROOT / "runs" / "_diag_dk_drift2.py"
    if not probe.exists():
        return False, "runs/_diag_dk_drift2.py is missing"
    h = hashlib.sha256()
    with probe.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        return False, ("the artefact was produced by a DIFFERENT version of "
                       f"the probe (artefact {want[:12]}, on disk "
                       f"{h.hexdigest()[:12]}) - re-run the probe")
    return True, ("a full run, three checkpoints, produced by THIS version "
                  "of the probe")


def check_withdrawals_are_in_place() -> tuple[bool, str]:
    """A falsified conclusion must be withdrawn IN PLACE, not quietly
    rewritten. This checks that the withdrawal blocks are still there and
    that the ratio claim is repeated identically everywhere."""
    p = ROOT / "docs" / "PRETRAIN_DIVERGENCE.md"
    if not p.exists():
        return False, "docs/PRETRAIN_DIVERGENCE.md is missing"
    t = p.read_text(encoding="utf-8")
    need = [
        ("the withdrawal header", "<!-- WITHDRAWN 2026-11-30 BEGIN -->"),
        ("the §3.5 header", "## 3.5"),
        ("the §5.1 withdrawal", "flat direction"),
    ]
    missing = [name for name, s in need if s not in t]
    if missing:
        return False, f"missing: {missing}"
    ratios = re.findall(r"drift direction raises the loss \*\*([\d.]+)×", t)
    if len(ratios) < 4:
        return False, (f"the ratio claim appears {len(ratios)} times, "
                       "expected at least 4")
    if len(set(ratios)) != 1:
        return False, f"the ratio claim differs between sites: {sorted(set(ratios))}"
    return True, f"withdrawals in place, the ratio claim identical in {len(ratios)} sites"


def _manifest_records() -> list[dict]:
    p = ROOT / "runs" / "corpus_real" / "manifest.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(j, list):
        return [f for f in j if isinstance(f, dict)]
    return []


def check_probe_reads_published_corpus() -> tuple[bool, str]:
    """The ONLY valid probe input is the PUBLISHED corpus.

    The local `data/v3` was rebuilt with a different tokenizer after the
    datasets were published, so any probe reading it is measuring a
    different function. The manifest in `runs/corpus_real/` is the record of
    the published bytes.
    """
    p = ROOT / "runs" / "corpus_real" / "manifest.json"
    if not p.exists():
        return False, "runs/corpus_real/manifest.json is missing"
    recs = _manifest_records()
    if not recs:
        return False, "the manifest records no files"
    want_tok = "73472b5cf7390b6565caaa890edb77178a247736416598fcae9b3db849b7deb2"
    shas = [r.get("sha256", "") for r in recs]
    if want_tok not in shas:
        # the tokenizer may be recorded separately from the shards
        tok = ROOT / "runs" / "corpus_real" / "tokenizer-32k-digit.json"
        if not tok.exists():
            return False, ("the manifest does not carry the published "
                           "tokenizer's sha256 and the tokenizer is missing")
        h = hashlib.sha256()
        with tok.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want_tok:
            return False, "the local tokenizer is NOT the published one"
    bad = [r.get("file") for r in recs if not r.get("size_ok", True)]
    if bad:
        return False, f"{len(bad)} shard(s) with a size mismatch: {bad[:3]}"
    return True, f"the published corpus is recorded ({len(recs)} shards)"


def check_no_weights_tracked() -> tuple[bool, str]:
    """No checkpoint or tokenised corpus may enter the git history."""
    rc, out = run(["git", "ls-files"])
    if rc != 0:
        return False, "git ls-files failed"
    bad = [ln for ln in out.splitlines()
           if ln.lower().endswith((".pt", ".pth", ".bin", ".safetensors"))
           and "tokenizer" not in ln.lower()]
    if bad:
        return False, f"{len(bad)} weight file(s) tracked: {bad[:3]}"
    return True, "no checkpoint or tokenised corpus is tracked"


def check_pretrain_kernel_fixes() -> tuple[bool, str]:
    rc, out = run([sys.executable, "runs/_validate_pretrain_kernel_fixes.py"])
    return _summary(rc, out)


def check_corpus_bytes_on_disk() -> tuple[bool, str]:
    """DEEP: re-hash the published corpus on disk and compare it with the
    manifest. This is what catches 'the local copy has drifted'."""
    base = ROOT / "runs" / "corpus_real"
    man = base / "manifest.json"
    if not man.exists():
        return False, "runs/corpus_real/manifest.json is missing"
    recs = _manifest_records()
    n = 0
    bad = []
    for r in recs:
        name = r.get("file")
        want = r.get("sha256")
        if not name or not want:
            continue
        p = base / name
        if not p.exists():
            bad.append(f"{name} (missing)")
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        n += 1
        if h.hexdigest() != want:
            bad.append(f"{name} (checksum mismatch)")
    # and the tokenizer, which is the thing that drifted in the first place
    tok = base / "tokenizer-32k-digit.json"
    want_tok = "73472b5cf7390b6565caaa890edb77178a247736416598fcae9b3db849b7deb2"
    if tok.exists():
        h = hashlib.sha256()
        with tok.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        n += 1
        if h.hexdigest() != want_tok:
            bad.append("tokenizer-32k-digit.json (not the published one)")
    else:
        bad.append("tokenizer-32k-digit.json (missing)")
    if bad:
        return False, f"{len(bad)} file(s) bad: {bad[:3]}"
    if n == 0:
        return False, "the manifest records nothing to hash"
    return True, f"{n} published file(s) re-hashed and matched"


def check_machine_limits() -> tuple[bool, str]:
    """`docs/MACHINE_LIMITS.md` must match the artefacts it describes.

    The document explains why two probes died on 2026-11-30. Every number
    in it was transcribed prose until this check existed, and transcribed
    prose drifts from the thing it describes.
    """
    rc, out = run([sys.executable, "runs/_verify_machine_limits.py"])
    return _summary(rc, out)


def check_nextstep_artifact() -> tuple[bool, str]:
    """The next-step artefact must be COMPLETE and GATED.

    The next-step probe resolves a paradox: the trajectory's loss rises,
    yet the census's one-step test says every step lowers the held-out
    loss. The probe answers it by reconstructing the trainer's EXACT next
    step - which is only believable if three things hold:

      * the replay is the trainer's data (V1a: two independent
        reconstructions of the data windows agree exactly);
      * the replay reproduces the checkpoint's own loss (V1b);
      * the probe reproduces the OTHER probe's census arm (V6) - if it
        cannot, its optimiser-state handling is wrong and everything it
        says, including its headline arm, is void.

    And the control must move EXACTLY nothing: an `lr = 0` arm that moved
    0.0001 would mean the arm was not measuring what it claims to.
    """
    p = ROOT / "runs" / "dk_nextstep.json"
    if not p.exists():
        return False, "runs/dk_nextstep.json is missing (the probe has not run)"
    j = json.loads(p.read_text(encoding="utf-8"))

    # the artefact must name the code that produced it, and that code must
    # be the code on disk right now
    want = j.get("probe_sha256")
    if not want:
        return False, "the artefact does not record the probe's sha256"
    probe = ROOT / "runs" / "_diag_dk_nextstep.py"
    if not probe.exists():
        return False, "runs/_diag_dk_nextstep.py is missing"
    h = hashlib.sha256()
    with probe.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        return False, (f"the artefact was produced by a DIFFERENT version of "
                       f"the probe (artefact {want[:12]}, on disk "
                       f"{h.hexdigest()[:12]}) - re-run the probe")

    # V1a: the structural order check
    v1a = j.get("v1a_order_structural") or {}
    if not v1a.get("checked"):
        return False, "V1a (the structural data-order check) was not run"
    if not v1a.get("agree"):
        return False, ("V1a FAILED: two independent reconstructions of the "
                       "trainer's data windows DISAGREE")

    # V1b: the numeric replay validation
    v1 = (j.get("v1b_replay_validation")
          or j.get("v1_replay_validation") or {})
    if not v1:
        return False, "V1b (the replay validation) was not run"
    if not v1.get("passed"):
        return False, (f"V1b FAILED: the replay does not reproduce the "
                       f"checkpoint's own loss (gap {v1.get('gap', 0.0):+.4f})")

    # all three checkpoints, with every arm present
    want_ck = {"step_1000.pt", "step_1250.pt", "step_1500.pt"}
    cks = j.get("checkpoints") or {}
    if set(cks) != want_ck:
        return False, (f"the artefact has {sorted(cks)}, expected "
                       f"{sorted(want_ck)}")
    for ck, row in cks.items():
        for key in ("v2_exact_next_step", "v3_lr0_control",
                    "v4_momentum_zeroed", "v5_census_batch"):
            if key not in row:
                return False, f"{ck} has no '{key}' arm"
        # the lr = 0 control must move EXACTLY nothing
        aft = (row.get("v3_lr0_control") or {}).get("after", {})
        bef = row.get("before", {})
        for src in ("fineweb-EVAL", "drills-EVAL"):
            if src in aft and src in bef:
                d = abs(aft[src] - bef[src])
                if d != 0.0:
                    return False, (f"the lr=0 control at {ck} moved {src} by "
                                   f"{d:.3e} - it must move exactly nothing")
        # V6: the cross-artefact gate
        v6 = row.get("v6_cross_artefact_gate") or {}
        if not v6.get("checked"):
            return False, f"V6 (the cross-artefact gate) was not run at {ck}"
        if not v6.get("passed"):
            return False, (f"V6 FAILED at {ck}: the probe does not reproduce "
                           f"the other probe's census arm (|diff| "
                           f"{v6.get('abs_diff', 0.0):.6f}) - nothing it says "
                           f"may be believed")
    return True, ("V1a, V1b, V3 and V6 all passed at three checkpoints, "
                  "produced by THIS version of the probe")


def check_defect8_fix() -> tuple[bool, str]:
    """Defect 8 must stay fixed: the saved optimiser state must be COPIED.

    The defect was that `Optimizer.load_state_dict` keeps the saved state
    tensors BY REFERENCE and `opt.step()` mutates them IN PLACE, so every
    arm that loaded the same checkpoint's optimiser state advanced a
    SHARED momentum. The artefact of the cheap fix-check records both
    halves of the proof:

      * the corrected census arm REPRODUCES the other probe's E8a to
        within the tolerance (the symptom of the defect was a consistent
        ~2x discrepancy); and
      * the checkpoint's saved state is UNCHANGED after the arm has
        stepped (the mechanism of the defect).

    This check reads the artefact rather than re-running the minute-long
    check, so the front door stays fast - but the artefact records the
    sha256 of the script that produced it, so a stale or hand-edited
    artefact fails.
    """
    p = ROOT / "runs" / "dk_defect8_fix_check.json"
    if not p.exists():
        return False, ("runs/dk_defect8_fix_check.json is missing - run "
                       "runs/_diag_dk_v5_repro_check.py")
    j = json.loads(p.read_text(encoding="utf-8"))
    if not j.get("reproduces"):
        return False, (f"the census arm does NOT reproduce the reference "
                       f"(|diff| {j.get('abs_diff', 0.0):.6f}, tolerance "
                       f"{j.get('tolerance', 0.01)})")
    if not j.get("saved_state_untouched"):
        return False, ("the checkpoint's saved optimiser state was MUTATED "
                       "by the arm - the defect is back")
    want = j.get("probe_sha256")
    if not want:
        return False, "the artefact does not record the check's sha256"
    script = ROOT / "runs" / "_diag_dk_v5_repro_check.py"
    if not script.exists():
        return False, "runs/_diag_dk_v5_repro_check.py is missing"
    h = hashlib.sha256()
    with script.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        return False, (f"the artefact was produced by a DIFFERENT version of "
                       f"the check (artefact {want[:12]}, on disk "
                       f"{h.hexdigest()[:12]}) - re-run it")
    return True, (f"the census arm reproduces the reference to "
                  f"{j.get('abs_diff', 0.0):.6f} nats and the saved state is "
                  f"untouched")


def check_nextstep_claims() -> tuple[bool, str]:
    """A SECOND, independent reading of the next-step numbers.

    The renderer proves the document matches the artefact. This proves the
    artefact's numbers are in the document, read again with different code.
    """
    rc, out = run([sys.executable, "runs/_verify_nextstep_claims.py"])
    return _summary(rc, out)


def check_carrier_artifact() -> tuple[bool, str]:
    """The carrier artefact must be COMPLETE and GATED at every checkpoint.

    The carrier probe answers the last open structural question: which
    parameter group's stored momentum carries the trajectory uphill? It is
    only believable if:

      * it was produced by THIS version of the probe (the artefact records
        the probe's sha256);
      * all four gates passed at ALL THREE checkpoints - G1 (the total
        momentum reproduces the other probe's E8b), G2 (the real step
        reproduces the other probe's E8a - the same CROSS-ARTEFACT gate
        that caught Defect 8), G3 (the decomposition is complete), G4 (the
        weight-decay-only baseline is still); and
      * the per-group decomposition has every group present.

    A failed gate here voids the whole decomposition, exactly as it does
    in the renderer.
    """
    p = ROOT / "runs" / "dk_carrier.json"
    if not p.exists():
        return False, "runs/dk_carrier.json is missing (the probe has not run)"
    j = json.loads(p.read_text(encoding="utf-8"))

    want = j.get("probe_sha256")
    if not want:
        return False, "the artefact does not record the probe's sha256"
    probe = ROOT / "runs" / "_diag_dk_carrier.py"
    if not probe.exists():
        return False, "runs/_diag_dk_carrier.py is missing"
    h = hashlib.sha256()
    with probe.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        return False, (f"the artefact was produced by a DIFFERENT version of "
                       f"the probe (artefact {want[:12]}, on disk "
                       f"{h.hexdigest()[:12]}) - re-run the probe")

    want_ck = {"step_1000.pt", "step_1250.pt", "step_1500.pt"}
    cks = j.get("checkpoints") or {}
    if set(cks) != want_ck:
        return False, (f"the artefact has {sorted(cks)}, expected "
                       f"{sorted(want_ck)}")
    # the groups with MEMBERS - a group with zero parameters has no arm,
    # so it is not a missing arm
    n_groups = len([g for g, n in (j.get("groups") or {}).items() if n])
    for ck, row in cks.items():
        gates = row.get("gates") or {}
        for name in ("G1", "G2", "G3", "G4"):
            g = gates.get(name) or {}
            if not g.get("checked"):
                return False, f"{name} was not run at {ck}"
            if not g.get("passed"):
                return False, (f"{name} FAILED at {ck} (|diff| "
                               f"{g.get('abs_diff', g.get('move', 0.0)):.6f}) - "
                               f"no partition may be claimed")
        pg = row.get("A_g_per_group") or {}
        if len(pg) != n_groups:
            return False, (f"{ck} has {len(pg)} groups, expected {n_groups}")
        if not (row.get("AALL_full_momentum") or {}).get("rise"):
            return False, f"{ck} has no total momentum rise"
        if not (row.get("AGRAD_full_step") or {}).get("delta"):
            return False, f"{ck} has no AGRAD arm"
    return True, (f"all four gates passed at three checkpoints, "
                  f"{n_groups} groups, produced by THIS version of the probe")


def check_carrier_claims() -> tuple[bool, str]:
    """A SECOND, independent reading of the carrier numbers.

    The renderer proves the document matches the artefact. This proves the
    artefact's numbers are in the document, read again with different code,
    and re-derives the verdict with its own implementation of the
    registered rules.
    """
    rc, out = run([sys.executable, "runs/_verify_carrier_claims.py"])
    return _summary(rc, out)


def check_git_clean() -> tuple[bool, str]:
    rc, out = run(["git", "status", "--porcelain"])
    if rc != 0:
        return False, "git status failed"
    if out.strip():
        n = len(out.strip().splitlines())
        return False, f"{n} uncommitted change(s)"
    return True, "the working tree is clean"


def check_git_pushed() -> tuple[bool, str]:
    rc, head = run(["git", "rev-parse", "HEAD"])
    rc2, remote = run(["git", "rev-parse", "origin/master"])
    if rc or rc2:
        return False, "cannot read the git refs"
    if head.strip() != remote.strip():
        return False, (f"HEAD {head.strip()[:8]} != "
                       f"origin/master {remote.strip()[:8]}")
    return True, f"master == origin/master ({head.strip()[:8]})"


def build_checks(deep: bool, git: bool) -> list[Check]:
    checks = [
        Check("the parameter-space gate (the tied-parameter defect class)",
              func=check_paramspace),
        Check("the corrected probe's own self-test",
              func=check_selftest),
        Check("the renderer's fail-safe guards can FAIL",
              func=check_renderer_selftest),
        Check("the write-up matches its artefact",
              func=check_doc_matches_artefact),
        Check("every quoted number is in the artefact",
              func=check_claims),
        Check("the artefact is a FULL run (not the short mode)",
              func=check_artifact_is_full_run),
        Check("the falsified hypotheses are withdrawn in place",
              func=check_withdrawals_are_in_place),
        Check("the probe reads the PUBLISHED corpus",
              func=check_probe_reads_published_corpus),
        Check("the pretrain kernel's own fixes still validate",
              func=check_pretrain_kernel_fixes),
        Check("the machine-limits document matches its artefacts",
              func=check_machine_limits),
        Check("the Defect 8 fix holds (the saved optimiser state is copied)",
              func=check_defect8_fix),
        Check("the next-step artefact is complete and gated",
              func=check_nextstep_artifact),
        Check("every next-step number is in the document",
              func=check_nextstep_claims),
        Check("the carrier artefact is complete and gated",
              func=check_carrier_artifact),
        Check("every carrier number is in the document",
              func=check_carrier_claims),
        Check("no checkpoint or tokenised corpus is tracked",
              func=check_no_weights_tracked),
    ]
    if deep:
        checks.append(Check("the published corpus on disk is byte-identical",
                            func=check_corpus_bytes_on_disk, deep=True))
    if git:
        checks.append(Check("git: the working tree is clean",
                            func=check_git_clean))
        checks.append(Check("git: master is pushed", func=check_git_pushed))
    return checks


def print_table(checks: list[Check]) -> bool:
    width = max((len(c.name) for c in checks), default=10)
    ok_all = True
    print()
    print("=" * (width + 34))
    print(f"{'CHECK'.ljust(width)}  RESULT")
    print("=" * (width + 34))
    for c in checks:
        mark = "PASS" if c.ok else "FAIL"
        if not c.ok:
            ok_all = False
        print(f"{c.name.ljust(width)}  {mark:4}  {c.detail}")
    print("=" * (width + 34))
    n_fail = sum(1 for c in checks if not c.ok)
    n_pass = len(checks) - n_fail
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        print()
        print("VERDICT: FAIL")
        print("The divergence record is NOT intact. The failing line(s) above")
        print("must be understood before anything is quoted or published.")
        print()
        print("Nothing in this run was written. Every check is read-only.")
    else:
        print()
        print("VERDICT: PASS")
        print("The divergence record is intact: the probe's own gates pass,")
        print("the write-up matches its artefact, and every number in the")
        print("write-up is in the artefact.")
    return ok_all


def self_test() -> int:
    """Prove this file can report FAIL."""
    print("=" * 74)
    print("SELF-TEST: the verifier must be able to FAIL")
    print("=" * 74)
    results = []

    def record(name: str, ok: bool, detail: str = ""):
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
              + (f"   {detail}" if detail else ""))

    # a working check reads as PASS
    good = Check("a working check")
    good.ok = True
    good.detail = "1 passed, 0 failed"
    table = print_table([good])
    record("a working check is reported as PASS", table and good.ok)

    # a broken check reads as FAIL, and the verdict is FAIL
    bad = Check("a broken check")
    bad.ok = False
    bad.detail = "1 FAILED"
    table = print_table([bad])
    record("a broken check is reported as FAIL", (not table) and not bad.ok)

    # a check whose output cannot be parsed is a FAILURE, not a skip
    ok, detail = _summary(0, "nothing parsable here")
    record("an unparsable summary is a FAILURE, not a skip", not ok, detail)

    # a summary that says "0 passed, 0 failed" is a FAILURE
    ok, detail = _summary(0, "0 passed, 0 failed")
    record("'0 passed, 0 failed' is a FAILURE, not a skip", not ok, detail)

    # a summary with a failure in it is a FAILURE
    ok, detail = _summary(0, "3 passed, 1 failed")
    record("a summary with a failure is a FAILURE", not ok, detail)

    # a passing summary that also prints FAIL is a FAILURE
    ok, detail = _summary(0, "3 passed, 0 failed\n  [FAIL] something")
    record("a PASS summary that prints FAIL is a FAILURE", not ok, detail)

    # a non-zero exit is a FAILURE even with a good summary
    ok, detail = _summary(1, "3 passed, 0 failed")
    record("a non-zero exit is a FAILURE", not ok, detail)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = len(results) - n_pass
    print()
    print("=" * 74)
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        for name, ok, detail in results:
            if not ok:
                print(f"  FAILED: {name}   {detail}")
        return 1
    print("The verifier can report a failure, so its PASS means something.")
    return 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    deep = "--deep" in argv
    git = "--git" in argv
    checks = build_checks(deep, git)
    for c in checks:
        try:
            if c.func is not None:
                c.ok, c.detail = c.func()
            else:
                rc, out = run(c.argv)
                c.ok, c.detail = _summary(rc, out)
        except Exception as e:  # a check that raises is a FAILURE
            c.ok = False
            c.detail = f"raised {type(e).__name__}: {e}"
    ok = print_table(checks)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
