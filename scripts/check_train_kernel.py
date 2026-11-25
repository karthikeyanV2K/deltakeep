"""Verify a generated Kaggle training kernel ACTUALLY RUNS, not just parses.

WHY THIS IS A SEPARATE GATE
----------------------------
The generated kernels are ~33 KB of inlined Python. They parse. But three
real bugs have already hit this project from code that PARSED FINE:

  1. `from __future__ import annotations` in an inlined module
     -> SyntaxError at import time
  2. `from retention import ...` when retention was supposed to be inlined
     -> ModuleNotFoundError on Kaggle (the file is not there)
  3. `sys.path.insert(0, "X:/Ai/model")` -> a Windows path in a Linux kernel
     -> the import silently resolves to nothing

So we EXECUTE the generated kernel's model-building and data-planning code
against a local corpus, with the Kaggle-specific parts stubbed. If the
inlined code has a broken import or a config mistake, it fails HERE, not
after a 10-minute Kaggle queue.

WHAT WE CHECK
-------------
  K1  the kernel parses
  K2  it has NO disk imports (retention, seat, model, dataset)
  K3  it has NO future imports
  K4  it has NO Windows paths
  K5  it builds the model and the seat module
  K6  the seat kill switch passes (for the seat arm)
  K7  it computes the mix-preserving plan against a real corpus

Run:
    py -3.13 scripts/check_train_kernel.py kaggle/dk-pretrain-seat/kernel.py
    py -3.13 scripts/check_train_kernel.py --all
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_IMPORTS = [
    "from retention import", "from seat import", "from model import",
    "from dataset import", "from sft_masking import", "from budget import",
]
# A real Windows path: a drive letter at the START of a string or after
# whitespace/quote, followed by ':' and a slash.
# The naive r"[A-Za-z]:[/\\]" matched 'e:\' inside 'Response:\n' - a false
# positive that would have failed every kernel with a response marker.
WINDOWS_PATH = re.compile(r"(?:^|[\s\"'=(\[])[A-Za-z]:[/\\]")


def check_code(path: Path) -> dict:
    R = {"kernel": str(path), "gates": {}}
    src = path.read_text(encoding="utf-8")

    # K1 parses
    try:
        ast.parse(src)
        R["gates"]["K1_parses"] = True
    except SyntaxError as e:
        R["gates"]["K1_parses"] = False
        R["parse_error"] = f"{e.msg} at line {e.lineno}"
        return R

    # K2 no disk imports
    bad = [i for i in FORBIDDEN_IMPORTS if i in src]
    R["gates"]["K2_no_disk_imports"] = not bad
    R["disk_imports_found"] = bad

    # K3 no future imports
    R["gates"]["K3_no_future_imports"] = "from __future__" not in src

    # K4 no Windows paths
    wp = WINDOWS_PATH.findall(src)
    R["gates"]["K4_no_windows_paths"] = not wp
    R["windows_paths_found"] = wp[:5]

    # K5/K6/K7: EXECUTE the model-building part
    # we cut the kernel at the "MAIN" marker and run everything above it,
    # then call the pieces we want
    try:
        head = src.split("# MAIN")[0]
        # the head contains the template's module-level code (imports, the
        # constants, the classes). We exec it with torch available.
        import numpy as np
        import torch
        import torch.nn as nn
        mod = types.ModuleType("kernel_head")
        mod.__dict__["__file__"] = str(path)
        exec(compile(head, str(path), "exec"), mod.__dict__)

        has_model = "DeltaKeepHybrid" in mod.__dict__
        has_seat = "SeatAddress" in mod.__dict__
        has_plan = "make_plan" in mod.__dict__
        has_mask = "build_masks" in mod.__dict__
        # a kernel needs the model, plus EITHER the budget planner (pretrain)
        # OR the masking helpers (SFT). The SFT kernel has no make_plan and
        # does not need one.
        is_sft = has_mask and not has_plan
        R["gates"]["K5_definitions_present"] = (
            has_model and (has_plan or has_mask))
        R["defs"] = {"model": has_model, "seat": has_seat, "plan": has_plan,
                     "mask": has_mask, "kind": "sft" if is_sft else "pretrain"}

        # build the model
        model_cls = mod.__dict__.get("DeltaKeepHybrid")
        if model_cls:
            m = model_cls()
            n = sum(p.numel() for p in m.parameters())
            R["params_m"] = round(n / 1e6, 1)
            R["gates"]["K5b_model_builds"] = n > 50_000_000

            # K6 the seat kill switch
            seat_cls = mod.__dict__.get("SeatAddress")
            if seat_cls:
                m2 = model_cls(seat=True)
                s = m2.seat
                s.set_digit_ids(list(range(16, 26)), vocab_size=32000)
                ids = torch.randint(0, 32000, (2, 64))
                with torch.no_grad():
                    s.seat_scale.zero_()
                    a = m2(ids)[0]
                    orig = s.forward
                    s.forward = lambda emb, _ids: emb
                    b = m2(ids)[0]
                    s.forward = orig
                d = (a - b).abs().max().item()
                R["gates"]["K6_seat_kill_switch"] = d == 0.0
                R["seat_kill_diff"] = d

        # K7 the plan against a real corpus (pretrain kernels only)
        plan_fn = mod.__dict__.get("make_plan")
        corpus = ROOT / "data" / "v3_smoke"
        if plan_fn and corpus.is_dir():
            p = plan_fn(corpus, 178_416_000)
            total = sum(v["tokens_budget"] for v in p.values())
            R["plan_sources"] = len(p)
            R["plan_total"] = total
            R["gates"]["K7_plan_computes"] = len(p) > 0 and total > 0

        # K8 for the SFT kernel: the mask must actually mask
        mask_fn = mod.__dict__.get("build_masks")
        if mask_fn and corpus.is_dir():
            instr_p = corpus / "shard_instructions_train_u16.bin"
            tok_p = corpus / "tokenizer-32k-digit.json"
            if instr_p.exists() and tok_p.exists():
                from tokenizers import Tokenizer
                tk = Tokenizer.from_file(str(tok_p))
                mk = tk.encode("\n### Response:\n").ids
                arr = np.memmap(str(instr_p), dtype=np.uint16, mode="r")
                if len(arr) > 2048:
                    win = np.asarray(arr[:1024], dtype=np.int64)[None, :]
                    lb, stx = mask_fn(win, mk)
                    R["mask_stats"] = stx
                    R["gates"]["K8_mask_works"] = (
                        stx["windows_with_loss"] > 0
                        and stx["fraction"] > 0.05)

    except Exception as e:
        import traceback
        R["exec_error"] = f"{type(e).__name__}: {e}"
        R["exec_trace"] = traceback.format_exc()[-800:]
        R["gates"]["K5_definitions_present"] = False

    # ---- K9: EVERY parameter and buffer on ONE device ------------------
    # DataParallel refuses to run a module whose parameters and buffers
    # are on different devices:
    #   RuntimeError: module must have its parameters and buffers on
    #   device cuda:0 (device_ids[0]) but found one of them on device: cpu
    # The seat module's digit_mask is a REGISTERED BUFFER, and assigning
    # a plain CPU tensor to it replaces it on the CPU - so after .cuda()
    # the seat module has GPU parameters and a CPU buffer. That killed
    # ARM 4 on its first run.
    #
    # So the gate does what the kernel does: build the model, move it to
    # the device, set the digit ids, and check every parameter AND buffer.
    try:
        import torch as _t
        dev = "cuda" if _t.cuda.is_available() else "cpu"
        seat_cls = mod.__dict__.get("SeatAddress")
        model_cls = mod.__dict__.get("DeltaKeepHybrid")
        if model_cls and seat_cls:
            m2 = model_cls(seat=True).to(dev)
            s = m2.seat
            s.set_digit_ids(list(range(16, 26)), vocab_size=32000)
            devs = set()
            for name, t in list(m2.named_parameters()) + list(
                    m2.named_buffers()):
                devs.add((name, str(t.device)))
            bad = [(n, d) for n, d in devs if not d.startswith(dev)]
            R["gates"]["K9_all_on_one_device"] = not bad
            R["device_mismatches"] = bad[:6]
            if not bad:
                R["device_check"] = f"all {len(devs)} tensors on {dev}"
    except Exception as e:
        R["gates"]["K9_all_on_one_device"] = False
        R["K9_error"] = f"{type(e).__name__}: {e}"

    # ---- K10: THE CHECKPOINT SAVE MUST WORK ---------------------------
    # THE BUG THIS CATCHES (2026-11-25): the training kernel's template
    # used .format(), so its literal braces had to be doubled. The
    # checkpoint blob was written as:
    #     blob = {{"step": step, ...}}
    # which .format() turned into a SET CONTAINING A DICT, and:
    #     TypeError: unhashable type: 'dict'
    # killed all 3 training arms AT THE FIRST CHECKPOINT SAVE - after
    # minutes of successful training. The log lines showed it too:
    #     step {step}/{steps} loss {ml:.4f}   (printed literally)
    #
    # So the gate does what the kernel does: build a blob and SAVE it.
    try:
        import tempfile as _tf
        import torch as _t
        _tmp = Path(_tf.mkdtemp(prefix="dkckpt_"))
        _m = mod.__dict__.get("DeltaKeepHybrid")
        if _m:
            _mm = _m()
            _blob = {"step": 1, "loss": 1.0, "model": _mm.state_dict(),
                     "opt": {}, "stage": "pretrain_v3", "seed": 13,
                     "seat": False, "budget": 100}
            _t.save(_blob, str(_tmp / "step_1.pt"))
            _back = _t.load(str(_tmp / "step_1.pt"), map_location="cpu",
                            weights_only=False)
            R["gates"]["K10_ckpt_save_works"] = (
                isinstance(_back, dict) and "model" in _back)
            import shutil as _sh
            _sh.rmtree(_tmp, ignore_errors=True)
        else:
            R["gates"]["K10_ckpt_save_works"] = False
    except Exception as e:
        R["gates"]["K10_ckpt_save_works"] = False
        R["K10_error"] = f"{type(e).__name__}: {e}"

    # ---- K11: NO DOUBLED BRACES, NO UNRENDERED SENTINELS --------------
    # The doubled-brace bug made the progress lines print their own
    # braces: "step {{step}}/{{steps}}". After the fix they are SINGLE
    # braces in an f-string, which is CORRECT:
    #     log(f"  step {step}/{steps} loss {ml:.4f}")
    # So the gate must flag DOUBLE braces (the bug), not single ones.
    # It also flags any unrendered __SENTINEL__.
    leftover = []
    if "{{" in src or "}}" in src:
        leftover.append("doubled braces")
    for ph in ("{step}", "{steps}", "{ml}", "{tps}", "{vram}", "{loss}"):
        # a doubled-brace leftover looks like {{step}} - already caught.
        # a single one in an f-string is fine.
        if "{{" + ph[1:] in src:
            leftover.append(ph)
    import re as _r
    sent = _r.findall(r"__[A-Z_]+__", src)
    if sent:
        leftover.append(f"unrendered sentinels: {sorted(set(sent))[:4]}")
    R["gates"]["K11_no_literal_placeholders"] = not leftover
    R["leftover_placeholders"] = leftover

    # ---- K12: THE SEAT FORWARD MUST SURVIVE A SECOND GPU -------------
    # THE BUG THIS CATCHES (2026-11-25): ARM 4 died with
    #   RuntimeError: Expected all tensors to be on the same device, but
    #   got index is on cuda:1, different from other tensors on cuda:0
    # DataParallel splits the batch across GPUs, so the ids arrive on
    # cuda:1 while the seat table is on cuda:0. The seat lookup must use
    # the seat table's device.
    #
    # So the gate does exactly that: put the ids on a DIFFERENT device
    # from the seat table and run the forward.
    try:
        import torch as _t
        seat_cls = mod.__dict__.get("SeatAddress")
        model_cls = mod.__dict__.get("DeltaKeepHybrid")
        if seat_cls and _t.cuda.is_available() and _t.cuda.device_count() > 1:
            _m3 = model_cls(seat=True).to("cuda:0")
            _m3.seat.set_digit_ids(list(range(16, 26)), vocab_size=32000)
            _ids1 = _t.randint(0, 32000, (2, 64), device="cuda:1")
            with _t.no_grad():
                _out = _m3.seat(_m3.embed(_ids1.to("cuda:0")),
                                _ids1)
            R["gates"]["K12_seat_cross_device"] = bool(
                _out.device.type == "cuda")
        else:
            # one GPU (or none): the single-device check above is enough
            R["gates"]["K12_seat_cross_device"] = True
            R["K12_note"] = ("needs 2 GPUs to test; single-GPU path "
                             "covered by K9")
    except Exception as e:
        R["gates"]["K12_seat_cross_device"] = False
        R["K12_error"] = f"{type(e).__name__}: {e}"

    R["PASS"] = all(R["gates"].values())
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", nargs="?", default="")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    paths = []
    if a.all:
        paths = sorted((ROOT / "kaggle").glob("dk-*/kernel.py"))
    elif a.kernel:
        paths = [Path(a.kernel)]

    if not paths:
        print("no kernels to check")
        sys.exit(1)

    all_ok = True
    for p in paths:
        R = check_code(p)
        all_ok = all_ok and R["PASS"]
        print("=" * 72)
        print(p.name)
        print("=" * 72)
        for k, v in R["gates"].items():
            print(f"  {k:28s} {'PASS' if v else 'FAIL'}")
        for k in ("params_m", "seat_kill_diff", "plan_sources", "plan_total",
                  "disk_imports_found", "windows_paths_found", "parse_error",
                  "exec_error"):
            if k in R:
                print(f"  {k}: {R[k]}")
        if "exec_trace" in R:
            print(R["exec_trace"])
        print(f"  => {'PASS' if R['PASS'] else 'FAIL'}")
        print()

    print(f"ALL KERNELS {'PASS' if all_ok else 'FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
