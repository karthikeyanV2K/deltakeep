"""O(1)-pathway parity test (red-team follow-up #2).

Verifies, against a trained checkpoint:
  P1  chunked prefill (state carry) == full-seq forward, fp32 strict
  P2  pos0 threading across prefill calls == full pass (rope continuity,
      the exact thing the prefill-pos0 bug broke; chunk=400 is 512-unaligned)
  P3  single-call prefill == manual chunk loop (expect exactly 0)
  P4  bf16(AMP) matched-precision re-run (informational: AMP rounding)
  P5  step_token incremental == full pass fp32 (informational)

Run:  py -3.13 X:/Ai/eval/o1_parity.py --ckpt X:/Ai/kaggle/v2big-runner/log19/ai/train/ckpts/latest.pt
"""
import argparse, os, sys
sys.path.insert(0, "X:/Ai/model")
os.environ.setdefault("XAI_MODEL", "305m")
import torch
from model import DeltaKeepHybrid

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
a = ap.parse_args()
torch.manual_seed(0)
model = DeltaKeepHybrid().cuda().eval()
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(c["model"])
print(f"ckpt step={c['step']} (device={torch.cuda.get_device_name(0)})")


def chunked(ids, chunk, amp):
    lg, st, ac = None, None, None
    with torch.no_grad():
        for s in range(0, len(ids), chunk):
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                lg, st, ac, _ = model.prefill(ids[s:s + chunk].view(1, -1), st, ac, s)
    return lg


def full(ids, amp):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
        return model(ids.view(1, -1))[0][-1]


for amp in (False, True):
    tag = "fp32" if not amp else "bf16"
    for L, CH in ((1024, 512), (1024, 400), (4096, 400), (4096, 512)):
        ids = torch.randint(0, 32000, (L,), device="cuda")
        lp, lf = chunked(ids, CH, amp), full(ids, amp)
        d = (lp[0] - lf).abs().max().item()
        tol = 0.15 if CH == 512 else 0.35
        tol = tol * (1 if not amp else 2)
        print(f"[{tag}] L={L} chunk={CH}  max|dlogits| = {d:.4g}  "
              f"{'PASS' if d < tol else 'FAIL'}"
              f"  (envelope: cuBLAS M-shape rounding + fp16/bf16 quantization"
              f"{' - chunk=400 is M-mismatched by design' if CH == 400 else ''})")
        torch.cuda.empty_cache()

L = 4096
ids = torch.randint(0, 32000, (L,), device="cuda")
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    lg_single, _, _, pos_single = model.prefill(ids.view(1, -1))
    lp = chunked(ids, 512, True)[0]
    d3 = (lg_single[0] - lp).abs().max().item()
print(f"P3 single-prefill vs manual chunk loop d = {d3:.4g} (pos returned {pos_single}) "
      f"{'PASS' if d3 == 0.0 else 'FAIL'}")

L2 = 2052
ids2 = ids[:L2]
lf2 = full(ids2, False)
with torch.no_grad():
    cur, st, ac, p = model.prefill(ids2[:4].view(1, -1))
    for i in range(4, L2):
        lg, st, ac = model.step_token(int(ids2[i]), st, ac, p)
        p += 1
        if i == L2 - 1:
            fin = lg[0]
d4 = (fin - lf2).abs().max().item()
print(f"P5 prefill+fp32-step loop vs forward d = {d4:.4g} (informational)")
