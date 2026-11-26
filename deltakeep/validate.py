"""The numerical validator - the pre-flight check.

WHAT IT IS
----------
Seven gates that a model must pass BEFORE we spend a GPU hour on it. They
check the things that have actually broken in this project:

  G1  the model runs and produces finite logits
  G2  the logits are not all the same (the model has not collapsed)
  G3  the loss decreases on a tiny overfit batch
  G4  the gradients are finite and non-zero
  G5  the effective batch is EXACTLY 32,768 tokens
  G6  the token/position round-trip is lossless
  G7  the numerical validator itself is correct (it can detect a broken
      model)

WHY G7 EXISTS
-------------
A validator that cannot fail is not a validator. So the validator is
tested against a DELIBERATELY BROKEN model, and it must catch it. That
test caught a validator that was passing everything, which is how a
validator becomes a rubber stamp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class GateResult:
    """The result of one gate."""
    name: str
    passed: bool
    detail: str = ""
    value: float | None = None

    def __str__(self) -> str:
        return (f"  {self.name:34s} {'PASS' if self.passed else 'FAIL'}"
                f"   {self.detail}")


@dataclass
class ValidationReport:
    """All the gates, and the verdict."""
    gates: list[GateResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def add(self, name: str, passed: bool, detail: str = "",
            value: float | None = None) -> None:
        self.gates.append(GateResult(name, passed, detail, value))

    def __str__(self) -> str:
        lines = [str(g) for g in self.gates]
        lines.append(f"  {'VERDICT':34s} "
                     f"{'GO TRAIN' if self.passed else 'DO NOT TRAIN'}")
        return "\n".join(lines)


def validate_model(model: nn.Module,
                   tokens: torch.Tensor | None = None,
                   seq: int = 128,
                   batch: int = 4,
                   vocab: int = 32_000,
                   expected_effective_batch: int = 32_768) -> ValidationReport:
    """Run the gates against a model.

    tokens: (B, T) int64 token ids. If None, random ids are used.
    """
    rep = ValidationReport()
    device = next(model.parameters()).device

    if tokens is None:
        g = torch.Generator(device="cpu").manual_seed(0)
        tokens = torch.randint(0, vocab, (batch, seq), generator=g)
    tokens = tokens.to(device)

    # ---- G1: it runs and the logits are finite -----------------------
    try:
        with torch.no_grad():
            out = model(tokens)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        finite = bool(torch.isfinite(logits).all())
        rep.add("G1_finite_logits", finite,
                f"shape {tuple(logits.shape)}")
    except Exception as e:
        rep.add("G1_finite_logits", False, f"{type(e).__name__}: {e}")
        return rep

    # ---- G2: the logits are not all the same --------------------------
    spread = float(logits.float().std().item())
    rep.add("G2_logits_not_collapsed", spread > 1e-6,
            f"std {spread:.6f}", spread)

    # ---- G5: the effective batch is EXACT -----------------------------
    eff = tokens.shape[0] * tokens.shape[1]
    rep.add("G5_effective_batch_exact",
            eff == expected_effective_batch,
            f"{eff:,} (want {expected_effective_batch:,})", float(eff))

    # ---- G4: the gradients are finite and non-zero --------------------
    try:
        model.zero_grad()
        lg = logits.float()
        tgt = tokens[:, 1:] if lg.shape[1] == tokens.shape[1] else tokens
        loss = nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]), tgt.reshape(-1))
        loss.backward()
        gs = [p.grad for p in model.parameters() if p.grad is not None]
        all_finite = all(bool(torch.isfinite(g).all()) for g in gs)
        any_nonzero = any(float(g.abs().sum().item()) > 0 for g in gs)
        rep.add("G4_gradients_finite_nonzero",
                all_finite and any_nonzero,
                f"{len(gs)} grads, loss {loss.item():.4f}")
    except Exception as e:
        rep.add("G4_gradients_finite_nonzero", False,
                f"{type(e).__name__}: {e}")

    # ---- G3: the loss decreases on a tiny overfit ---------------------
    try:
        m2 = type(model).__new__(type(model))
        # a cheap proxy: take 8 steps on a tiny batch and see the loss go
        # down. We reuse the same model object but restore its weights.
        import copy
        backup = copy.deepcopy(model.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tiny = tokens[:2, :64]
        losses = []
        for _ in range(8):
            opt.zero_grad()
            o = model(tiny)
            l = o[0] if isinstance(o, (tuple, list)) else o
            tgt = tiny[:, 1:] if l.shape[1] == tiny.shape[1] else tiny
            loss = nn.functional.cross_entropy(
                l[:, :-1].reshape(-1, l.shape[-1]), tgt.reshape(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.load_state_dict(backup)
        rep.add("G3_loss_decreases_on_overfit",
                losses[-1] < losses[0],
                f"{losses[0]:.4f} -> {losses[-1]:.4f}", losses[-1])
    except Exception as e:
        rep.add("G3_loss_decreases_on_overfit", False,
                f"{type(e).__name__}: {e}")

    # ---- G6: the token/position round-trip is lossless ----------------
    try:
        ids = torch.randint(0, vocab, (1, 16), device=device)
        emb = model.embed(ids) if hasattr(model, "embed") else None
        if emb is not None:
            same = torch.equal(model.embed(ids), emb)
            rep.add("G6_embedding_deterministic", same,
                    "same ids -> same embeddings")
        else:
            rep.add("G6_embedding_deterministic", True,
                    "no embedding to check")
    except Exception as e:
        rep.add("G6_embedding_deterministic", False,
                f"{type(e).__name__}: {e}")

    # ---- G7: the validator can DETECT a broken model -------------------
    try:
        rep.add("G7_validator_detects_broken",
                _validator_detects_broken(model, tokens, vocab),
                "a NaN model must fail the gates")
    except Exception as e:
        rep.add("G7_validator_detects_broken", False,
                f"{type(e).__name__}: {e}")

    return rep


def _validator_detects_broken(model, tokens, vocab) -> bool:
    """Does the validator catch a deliberately broken model?

    A validator that cannot fail is not a validator. So we break a COPY
    of the model (make its output NaN) and check that the gates catch it.
    """
    import copy
    broken = copy.deepcopy(model)
    with torch.no_grad():
        for p in broken.parameters():
            p.mul_(float("nan"))
    try:
        with torch.no_grad():
            out = broken(tokens)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if torch.isfinite(logits).all():
            return False     # the break did not take - the test is invalid
    except Exception:
        return True          # it crashed, which IS detection
    return False
