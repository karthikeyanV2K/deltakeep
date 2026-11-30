"""Does `opt.step()` mutate the SAVED optimizer state in place?

    python runs/_diag_dk_optstate_alias.py

THE QUESTION
============
PyTorch's `Optimizer.load_state_dict` copies the saved group's hyperparameters
but keeps the saved **state tensors** as they are when no dtype/device
conversion is needed. So two optimisers loaded from the same saved state can
end up holding THE SAME `exp_avg` / `exp_avg_sq` tensors - and `opt.step()`
updates them IN PLACE.

If that is true, then loading the same checkpoint's optimizer state into
several arms and stepping each one gives each arm a *progressively
advanced* momentum - and the arms stop being independent. The next-step
probe's V6 gate failed with a consistent ~2x discrepancy, and this is the
mechanism that would produce exactly that.

This script answers the question with the REAL checkpoint, and then shows
the fix: `copy.deepcopy` the saved state before loading it.
"""
from __future__ import annotations

import copy
import importlib.util
import pathlib
import sys

import torch

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CK = "step_1000.pt"


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    net = d2.build_net()
    blob = d2.load_blob(ROOT / "runs" / "s13_output" / "ckpts" / CK)
    lr = d2.lr_at(int(blob.get("step", 0) or 0))
    saved = blob["opt"]
    params = list(net.parameters())

    # the first state entry, and its exp_avg
    key0 = next(iter(saved["state"].keys()))
    ea0 = saved["state"][key0]["exp_avg"]
    print("=" * 76)
    print("DOES opt.step() MUTATE THE SAVED OPTIMIZER STATE?")
    print("=" * 76)
    print(f"checkpoint {CK}, optimiser state has {len(saved['state'])} "
          f"entries")

    # ---- load the SAME saved state into two optimisers ----
    o1 = torch.optim.AdamW(params, lr=lr, betas=d2.BETAS, weight_decay=d2.WD)
    o1.load_state_dict(saved)
    o2 = torch.optim.AdamW(params, lr=lr, betas=d2.BETAS, weight_decay=d2.WD)
    o2.load_state_dict(saved)

    # the state is keyed by the PARAMETER OBJECT
    p0 = params[0]
    st1 = o1.state[p0]
    st2 = o2.state[p0]
    print()
    print("1. ARE THE TWO OPTIMISERS SHARING THE SAME STATE TENSORS?")
    print(f"   o1's exp_avg IS the saved tensor : "
          f"{st1.get('exp_avg') is ea0}")
    print(f"   o2's exp_avg IS o1's exp_avg     : "
          f"{st2.get('exp_avg') is st1.get('exp_avg')}")

    # ---- give them a gradient and step o1 ----
    before = ea0.detach().clone()
    net.zero_grad(set_to_none=True)
    for p in params:
        if p.grad is None:
            p.grad = torch.full_like(p, 0.01)
    o1.step()
    after = saved["state"][key0]["exp_avg"]
    print()
    print("2. AFTER ONE opt.step()")
    print(f"   the SAVED exp_avg changed?          "
          f"{not torch.equal(before, after)}")
    moved = (after - before).abs().max().item()
    print(f"   max |change| in the saved exp_avg   {moved:.6e}")
    print(f"   o2's exp_avg (loaded BEFORE the step) now reads "
          f"{st2['exp_avg'].flatten()[:3].tolist()}")
    print(f"   the saved exp_avg now reads          "
          f"{after.flatten()[:3].tolist()}")

    # ---- the fix ----
    print()
    print("3. THE FIX: deepcopy the saved state before loading it")
    saved2 = blob["opt"]
    ea_before = saved2["state"][key0]["exp_avg"].detach().clone()
    o3 = torch.optim.AdamW(params, lr=lr, betas=d2.BETAS, weight_decay=d2.WD)
    o3.load_state_dict(copy.deepcopy(saved2))
    net.zero_grad(set_to_none=True)
    for p in params:
        if p.grad is None:
            p.grad = torch.full_like(p, 0.01)
    o3.step()
    ea_after = saved2["state"][key0]["exp_avg"]
    print(f"   the saved exp_avg changed?          "
          f"{not torch.equal(ea_before, ea_after)}")
    print(f"   max |change| in the saved exp_avg   "
          f"{(ea_after - ea_before).abs().max().item():.6e}")
    print()
    if not torch.equal(ea_before, ea_after):
        print("   => WITHOUT the deepcopy, the saved state is mutated in "
              "place.")
        print("      Every arm that loads it advances the shared momentum.")
    else:
        print("   => the saved state is NOT mutated; the hypothesis is "
              "wrong.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
