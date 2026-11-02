"""DELTAKEEP parity + smoke harness. RUN BEFORE ANY TRAINING.

    py -3.13 -m deltakeep.eval.parity      (CPU, seconds)

T1  chunked carry (20+28) == full prefill, <=1e-5
T2  triple carry (15+18+15) == full, <=1e-5
T3  window eviction: long sequence, carried trims == full pass trims, <=1e-5
T4  analytic one-step memory == DeltaMemory.step, <=1e-6 (guards the equation)
T5  backward smoke: finite loss, nonzero finite grads
"""
import sys

import torch
import torch.nn.functional as F

from deltakeep.core.memory import DeltaMemory
from deltakeep.core.model import DeltaKeep, param_count

FAILS = []


def check(name, d, tol):
    ok = d <= tol
    print(f'{name.replace("_", " ").ljust(30)}: {d:.3e}  [{"PASS" if ok else "FAIL"}]')
    if not ok:
        FAILS.append(name)


def main():
    torch.manual_seed(0)
    print(f'param counts: tiny={param_count("tiny"):,} s={param_count("s"):,} '
          f'm={param_count("m"):,}')
    m = DeltaKeep('tiny').eval()
    V = m.cfg['vocab']
    ids = torch.randint(0, V, (2, 48))

    with torch.no_grad():
        # T1 two-chunk carry
        lo, st = m(ids, None, 0)
        la, sa = m(ids[:, :20], None, 0)
        lb, sb = m(ids[:, 20:], sa, 20)
        check('T1_carry_2', (lo[:, 20:] - lb).abs().max().item(), 1e-5)

        # T2 three-chunk carry
        _, s1 = m(ids[:, :15], None, 0)
        x2, s2 = m(ids[:, 15:33], s1, 15)
        x3, _ = m(ids[:, 33:], s2, 33)
        d = max((lo[:, 15:33] - x2).abs().max().item(),
                (lo[:, 33:] - x3).abs().max().item())
        check('T2_carry_3', d, 1e-5)

        # T3 eviction window (long stream vs one-shot, long enough to trim)
        ids_l = torch.randint(0, V, (1, 200))
        lf, sfl = m(ids_l, None, 0)
        lp, spl = m(ids_l[:, :90], None, 0)
        lq, sql = m(ids_l[:, 90:], spl, 90)
        check('T3_carry_evict', (lf[:, 90:] - lq).abs().max().item(), 1e-5)

    # T4 analytic one-step
    with torch.no_grad():
        dm = DeltaMemory(128, 4).eval()
        x = torch.randn(2, 1, 128)
        S0 = torch.randn(2, 4, 32, 32)
        _, S1 = dm(x, S0)
        q, k, v, eta, dec = dm.proj(x)
        q, k, v = q[:, 0], k[:, 0], v[:, 0]
        et, dt = eta[:, 0].unsqueeze(-1), dec[:, 0].unsqueeze(-1)
        Sk = torch.einsum('bhij,bhj->bhi', S0, k)
        r = Sk - v
        S_ref = dt * (S0 - et * torch.einsum('bhi,bhj->bhij', r, k))
        check('T4_analytic_step', (S1 - S_ref).abs().max().item(), 1e-6)

    # T5 backward smoke
    lo, _ = m(ids, None, 0)
    loss = F.cross_entropy(lo[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))
    loss.backward()
    gsum = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
    finite = loss.item() == loss.item()
    ok = finite and gsum > 0 and gsum == gsum
    print(f'{"T5_backward_smoke".ljust(30)}: loss {loss.item():.4f} '
          f'gradsum {gsum:.2f}  [{"PASS" if ok else "FAIL"}]')
    if not ok:
        FAILS.append('T5_backward_smoke')

    if FAILS:
        print(f'RESULT: FAIL ({FAILS})')
        sys.exit(1)
    print('RESULT: ALL GREEN')


if __name__ == '__main__':
    main()
