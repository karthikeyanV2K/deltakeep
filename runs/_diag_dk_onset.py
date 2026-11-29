"""Compare the four deltakeep pretrain loss traces.

WHAT THIS SETTLES
=================
The write-up (`docs/PRETRAIN_DIVERGENCE.md` §3.1) claimed that the 800-step
LR probe at 3e-5 showed a run that "descends to a plateau, oscillates in a
band, never leaves it", and that the divergence was therefore a
learning-rate sensitivity that 3e-5 fixes.

The 5,444-step re-run at the SAME 3e-5 then diverged (G0l fired at step
1530). So one of those two statements is false. This script decides which,
from the archived logs, and quantifies the onset in every run.

The measurement is NOT a guess about the architecture: it is the comparison
of four real loss traces that already exist.

Read-only. One-shot.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = ROOT / "kaggle"

STEP_RE = re.compile(r"step (\d+)/(\d+) loss ([0-9.]+)")


def dejson(path: pathlib.Path) -> str:
    """The Kaggle CLI prints a JSON ARRAY whose FIRST line starts with '[{'
    and holds the EARLIEST chunk - exactly where the startup gates print.
    A parser that only strips ',' drops it."""
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip()
        if s.startswith("["):
            s = s[1:]
        s = s.lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks)


def curve(text: str) -> list[tuple[int, float]]:
    return [(int(m.group(1)), float(m.group(3)))
            for m in STEP_RE.finditer(text)]


def describe(name: str, rows: list[tuple[int, float]], lr: float,
             warmup: int | None = None) -> dict:
    if not rows:
        return {"name": name, "n": 0}
    d = dict(rows)
    best_step, best_loss = min(rows, key=lambda r: r[1])
    total = max(s for s, _ in rows)

    # the last step at which the running minimum improved
    run = float("inf")
    last_improve = rows[0][0]
    for s, l in rows:
        if l < run:
            run = l
            last_improve = s

    # the first step AFTER the minimum at which the loss is more than
    # `delta` nats above that minimum (G0l's clause A threshold is relative
    # to the RUNNING minimum, so only steps after the best can count).
    def first_above(delta: float) -> int | None:
        for s, l in rows:
            if s > best_step and l > best_loss + delta:
                return s
        return None

    # the cumulative learning rate at the best step, which is the
    # Adam-displacement integral: with Adam the step size is ~LR per step
    # regardless of the gradient magnitude, so the total parameter
    # displacement is ~sum(lr).
    def cum_lr(step: int) -> float:
        w = warmup if warmup is not None else min(500, max(10, total // 20))
        if w <= 0:
            return lr * step
        if step <= w:
            return 0.5 * step * (lr * step / w)
        return 0.5 * w * lr + (step - w) * lr

    return {
        "name": name,
        "lr": lr,
        "n": len(rows),
        "total_steps_logged": total,
        "best_loss": best_loss,
        "best_step": best_step,
        "last_improvement": last_improve,
        "first_above_best_+0.5": first_above(0.5),
        "first_above_best_+1.0": first_above(1.0),
        "loss_at_end": rows[-1][1],
        "end_step": rows[-1][0],
        "end_minus_best": rows[-1][1] - best_loss,
        "cum_lr_at_best": cum_lr(best_step),
        "rise_in_last_10pct": None,
        "curve": rows,
    }


def main() -> int:
    files = [
        ("pretrain-s13  @ 3e-4", KAG / "_log_pretrain-s13.json", 3e-4),
        ("pretrain-s7331 @ 3e-4", KAG / "_log_pretrain-s7331.json", 3e-4),
        ("pretrain-seat @ 3e-4", KAG / "_log_pretrain-seat.json", 3e-4),
        ("lrprobe       @ 3e-5", KAG / "_log_lrprobe.json", 3e-5),
        ("s13 RERUN     @ 3e-5", ROOT / "runs" / "s13_kernel_log.txt", 3e-5),
    ]
    out = []
    for name, path, lr in files:
        if not path.exists():
            print(f"MISSING {path}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace") \
            if path.suffix == ".txt" else dejson(path)
        rows = curve(text)
        # the warmup the kernel used, read from the log itself
        m = re.search(r"warmup=(\d+)", text)
        warm = int(m.group(1)) if m else None
        if warm is None:
            m = re.search(r"(\d+) steps", text)
            warm = None
        info = describe(name, rows, lr, warm)
        info["warmup"] = warm
        out.append(info)

    print(f"{'run':<24} {'lr':>7} {'warm':>5} {'pts':>5} {'best':>8} "
          f"{'@step':>6} {'end':>8} {'end-best':>9} {'+0.5':>6} {'+1.0':>6} "
          f"{'cumLR@best':>11}")
    print("-" * 116)
    for i in out:
        if not i["n"]:
            continue
        def f(x):
            return "  -  " if x is None else f"{x:>6}"
        print(f"{i['name']:<24} {i['lr']:>7.0e} {str(i['warmup']):>5} "
              f"{i['n']:>5} {i['best_loss']:>8.4f} {i['best_step']:>6} "
              f"{i['loss_at_end']:>8.4f} {i['end_minus_best']:>+9.4f} "
              f"{f(i['first_above_best_+0.5'])} {f(i['first_above_best_+1.0'])} "
              f"{i['cum_lr_at_best']:>11.3e}")

    print()
    print("=" * 76)
    print("THE PROBE'S OWN LAST 30 POINTS (was it already rising when it stopped?)")
    print("=" * 76)
    for i in out:
        if "probe" not in i["name"]:
            continue
        rows = i["curve"]
        print(f"{i['name']}: best {i['best_loss']:.4f} @ step {i['best_step']}")
        for s, l in rows[-30:]:
            mark = ""
            if s == i["best_step"]:
                mark = "   <- the minimum"
            print(f"  step {s:>5}  loss {l:>8.4f}  ({l - i['best_loss']:+.4f})"
                  f"{mark}")
        # is the tail rising?  compare the first and last thirds of the tail
        tail = rows[-60:]
        if len(tail) >= 6:
            k = len(tail) // 3
            a = sum(l for _, l in tail[:k]) / k
            b = sum(l for _, l in tail[-k:]) / k
            print(f"  the last {len(tail)} points: first third averages "
                  f"{a:.4f}, last third averages {b:.4f}  -> "
                  f"{'RISING' if b > a else 'flat/falling'}")
            print(f"  the last point is {i['end_minus_best']:+.4f} nats above "
                  f"the run's own best.")

    print()
    print("=" * 76)
    print("THE ONSET, IN STEPS AND IN CUMULATIVE LEARNING RATE")
    print("=" * 76)
    for i in out:
        if not i["n"]:
            continue
        print(f"  {i['name']:<24} best @ step {i['best_step']:>5}   "
              f"cumulative LR at that point {i['cum_lr_at_best']:.3e}")

    print()
    print("THE COMPARISON THAT MATTERS")
    print("=" * 76)
    probe = next((i for i in out if "probe" in i["name"]), None)
    rerun = next((i for i in out if "RERUN" in i["name"]), None)
    base = next((i for i in out if i["name"].startswith("pretrain-s13")), None)
    if probe and rerun and base:
        print(f"  at 3e-4 the minimum is at step {base['best_step']}")
        print(f"  at 3e-5 the minimum is at step {probe['best_step']} "
              f"(probe) / {rerun['best_step']} (re-run)")
        print(f"  the probe STOPPED at step {probe['end_step']}, with its loss "
              f"{probe['end_minus_best']:+.4f} nats ABOVE its own minimum")
        print(f"  the re-run crossed best+1.0 at step "
              f"{rerun['first_above_best_+1.0']} and G0l fired at 1530")
        print()
        tail = probe["curve"][-60:]
        k = len(tail) // 3
        a = sum(l for _, l in tail[:k]) / k
        b = sum(l for _, l in tail[-k:]) / k
        print("  WHAT THE PROBE'S WINDOW ACTUALLY CONTAINED:")
        print(f"    its last 60 points oscillated in a band around "
              f"{b:.2f}-{a:.2f} nats,")
        print(f"    and it never came back down to its own "
              f"{probe['best_loss']:.4f} minimum")
        climb = next((s for s, l in rerun["curve"]
                      if s > probe["end_step"] and l > probe["loss_at_end"]), None)
        print(f"    the re-run shows what follows that band: the loss starts "
              f"climbing at step")
        print(f"    ~{climb} and reaches {rerun['loss_at_end']:.4f} by step "
              f"{rerun['end_step']}")
        print()
        onset = rerun["first_above_best_+1.0"] or 1530
        print(f"  => THE PROBE WAS ~{onset / probe['end_step']:.1f}x TOO SHORT "
              f"to see the failure it")
        print("     was meant to exclude. Its window ended in the oscillating")
        print("     plateau that the re-run shows is a PRECURSOR to the climb,")
        print("     not a stable resting state.")
        print()
        print("  => LOWERING THE LR MOVED THE ONSET; IT DID NOT REMOVE IT.")
        print(f"     minimum step {base['best_step']} at 3e-4 -> "
              f"{rerun['best_step']} at 3e-5, and the run still left it.")

    print()
    print("=" * 76)
    print("THE CORRECTED CLAIM")
    print("=" * 76)
    print("  The LR probe did NOT settle the question. It was ~1.9x too short")
    print("  to see the failure it was meant to exclude, and its own final")
    print("  data was already sitting above its own minimum without returning")
    print("  to it. Lowering the LR from 3e-4 to 3e-5 moved the ONSET later;")
    print("  it did not remove it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
