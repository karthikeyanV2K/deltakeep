"""A GATE for the parameter-space defect class. It can FAIL.

    python runs/_diag_dk_paramspace_check.py

Exit code 0 = every check passed. Non-zero = at least one FAILED.

--------------------------------------------------------------------------
WHY THIS EXISTS
--------------------------------------------------------------------------
The first geometry probe (`_diag_dk_drift.py`, kept for provenance) carried
THREE measurement defects. Two of them were about the PARAMETER SPACE, and
both produced numbers that looked like findings:

  * The output head and the embedding are the SAME tensor
    (`model/model.py` line 155: `self.head.weight = self.embed.weight`).
    The state dict nevertheless carries BOTH keys. When the probe moved only
    "embed.weight" and called `load_state_dict`, the UNCHANGED "head.weight"
    was written into the shared parameter afterwards - so the "embed" group
    moved NOTHING and reported a rise of exactly +0.0000. That was read as
    "the embedding carries 0.0% of the rise", which was an ARTEFACT.

  * `named_parameters()` yields 121 unique tensors; `state_dict()` yields 129
    keys. A direction built from the state dict counts the tied tensor TWICE,
    so every length, every cosine and the random-direction control were
    computed in the wrong space.

Neither defect raised an exception, printed a warning, or produced a
suspicious number. They were only found by an explicit check.

This script is that check, turned into a GATE. It runs in seconds, reads no
corpus and no checkpoint, and exits non-zero if the parameter space is not
what the corrected probe assumes.

THE CHECKS
--------------------------------------------------------------------------
  C1  the number of unique parameters is the number the probe assumes (121)
  C2  the tied head IS the embedding (the premise of the fix)
  C3  a perturbation to "embed.weight" SURVIVES a load that re-establishes
      the tie - i.e. the corrected probe's plumbing actually works
  C4  a perturbation to "embed.weight" is VOIDED by a plain load_state_dict
      that carries both keys - i.e. the DEFECT is still live in the model and
      any probe that forgets to re-establish the tie will silently measure
      nothing. (This check PASSES when the perturbation IS voided.)
  C5  every unique parameter is assigned to exactly one group by the
      corrected probe's grouping function, and the groups cover 100% of the
      parameters with no overlap
  C6  the tied tensor's delta is counted ONCE in a direction built over the
      unique parameters, and TWICE in a direction built over the state dict -
      which is exactly the factor the v1 norm was off by

A check that cannot fail is not a check. Every one of these can.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

_spec = importlib.util.spec_from_file_location(
    "dk_model", ROOT / "model" / "model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dk_model"] = _mod
_spec.loader.exec_module(_mod)

EXPECTED_UNIQUE_PARAMS = 121
EXPECTED_STATE_DICT_KEYS = 129

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"   {detail}" if detail else ""))


def build_net():
    net = _mod.DeltaKeepHybrid(seat=False)
    net.eval()
    return net


def group_of(name: str) -> str:
    """The CORRECTED grouping - every UNIQUE parameter in exactly one group."""
    if name.startswith("embed"):
        return "embed(tied head)"
    if name.startswith("blocks"):
        idx = int(name.split(".")[1])
        kind = "attn" if idx in _mod.ATTN_LAYERS else "retention"
        if ".mlp." in name:
            return "mlp"
        if ".norm." in name:
            return "norms"
        return kind
    if name.startswith("norm"):
        return "norms"
    return "other"


GROUPS = ("embed(tied head)", "retention", "attn", "mlp", "norms", "other")


def main() -> int:
    print("=" * 74)
    print("THE PARAMETER-SPACE GATE")
    print("=" * 74)
    # The model is randomly initialised, so seed it: this gate's output
    # must be the same every time it is run, or it cannot be used as a
    # regression check.
    torch.manual_seed(0)
    net = build_net()

    # ---- C1: the counts ----
    np_names = [n for n, _ in net.named_parameters()]
    sd_keys = list(net.state_dict().keys())
    check("C1 the model has 121 UNIQUE parameters",
          len(np_names) == EXPECTED_UNIQUE_PARAMS,
          f"got {len(np_names)}")
    check("C1 the state dict has 129 keys",
          len(sd_keys) == EXPECTED_STATE_DICT_KEYS,
          f"got {len(sd_keys)}")

    # ---- C2: the tie ----
    tied = net.head.weight is net.embed.weight
    check("C2 the output head IS the embedding (one tensor, two keys)",
          tied and "head.weight" in sd_keys,
          f"head.weight is embed.weight: {tied}")

    # ---- C3: the CORRECTED plumbing works ----
    #     perturb embed.weight, load with the tie RE-ESTABLISHED, and the
    #     perturbation must survive. The expected value is the ORIGINAL
    #     value plus 1.0 - not 1.0 - because the embedding is not
    #     initialised at zero.
    base = {k: v.detach().clone() for k, v in net.state_dict().items()}
    original = float(net.embed.weight[0, 0].item())
    expected = original + 1.0
    perturbed = {k: v.detach().clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        perturbed["embed.weight"][0, 0] += 1.0
        perturbed["head.weight"] = perturbed["embed.weight"]
    net.load_state_dict(perturbed)
    got = float(net.embed.weight[0, 0].item())
    survived = abs(got - expected) < 1e-6
    check("C3 a perturbation SURVIVES when the tie is re-established",
          survived,
          f"net.embed.weight[0,0] = {got:.6f}, expected {expected:.6f} "
          f"(original {original:.6f} + 1.0)")

    # ---- C4: the DEFECT is still live (so the guard is necessary) ----
    net.load_state_dict(perturbed)
    with torch.no_grad():
        perturbed2 = {k: v.detach().clone() for k, v in net.state_dict().items()}
        perturbed2["embed.weight"][0, 0] += 1.0
    net.load_state_dict(perturbed2)
    got2 = float(net.embed.weight[0, 0].item())
    voided = abs(got2 - (expected + 1.0)) > 1e-6
    check("C4 a plain load_state_dict VOIDS the perturbation (the defect is live)",
          voided,
          f"net.embed.weight[0,0] = {got2:.6f}, expected "
          f"{expected + 1.0:.6f} (the unchanged 'head.weight' was written "
          f"over it)")
    # restore
    net.load_state_dict(base)

    # ---- C5: the grouping covers every parameter exactly once ----
    buckets: dict[str, list[str]] = {g: [] for g in GROUPS}
    ungrouped = []
    for n in np_names:
        g = group_of(n)
        if g not in buckets:
            ungrouped.append(n)
            g = "other"
        buckets[g].append(n)
    total = sum(len(v) for v in buckets.values())
    overlap = total - len(set(np_names))
    check("C5 every unique parameter lands in exactly one group",
          (not ungrouped) and overlap == 0 and total == len(np_names),
          f"{total} assignments over {len(np_names)} parameters, "
          f"{len(ungrouped)} ungrouped")
    check("C5 the tied head is counted ONCE, inside 'embed(tied head)'",
          len(buckets["embed(tied head)"]) == 1
          and buckets["embed(tied head)"] == ["embed.weight"],
          f"{buckets['embed(tied head)']}")

    # ---- C6: the double count is real and is exactly the factor ----
    #     build a direction over the UNIQUE parameters and one over the
    #     STATE DICT, and show the norms differ by the tied tensor.
    delta = {k: torch.full_like(v, 0.01) if v.is_floating_point() else v.clone()
             for k, v in net.state_dict().items()}
    sd_norm = float(sum(delta[k].float().pow(2).sum().item()
                        for k in sd_keys)) ** 0.5
    uniq = {n: delta[n] for n in np_names}
    uniq_norm = float(sum(uniq[n].float().pow(2).sum().item()
                           for n in np_names)) ** 0.5
    ratio = sd_norm / uniq_norm if uniq_norm else float("nan")
    check("C6 the state-dict norm OVER-counts the tied tensor",
          ratio > 1.02,
          f"|d| over the state dict = {sd_norm:.4f}, over the unique "
          f"parameters = {uniq_norm:.4f}, ratio = {ratio:.4f}")

    # ---- the verdict ----
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print()
    print("=" * 74)
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        print("THE PARAMETER SPACE IS NOT WHAT THE CORRECTED PROBE ASSUMES.")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name}   {detail}")
        return 1
    print("The corrected probe's parameter space is intact.")
    print("Any new probe must pass this gate before its numbers may be used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
