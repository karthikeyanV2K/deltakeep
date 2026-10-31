"""Isolate LocalAttn (block 3) parity on real trained weights after 3 retention blocks."""
import sys, os, torch
sys.path.insert(0, "X:/Ai/model")
os.environ.setdefault("XAI_MODEL", "305m")
from model import DeltaKeepHybrid

torch.manual_seed(1)
m = DeltaKeepHybrid().cuda().eval()
c = torch.load('X:/Ai/kaggle/v2big-runner/log19/ai/train/ckpts/latest.pt',
               map_location='cpu', weights_only=False)
m.load_state_dict(c['model'])
ids = torch.randint(0, 32000, (1, 1024), device='cuda')
with torch.no_grad():
    x = m.embed(ids)
    st = [None] * 3
    for i in range(3):
        b = m.blocks[i]
        h = b.n1(x)
        o, s_new = b.mix(h, st[i])
        st[i] = s_new
        x = x + o
        x = x + b.mlp(b.n2(x))
    A = m.blocks[3].mix
    xin = m.blocks[3].n1(x)
    yf = A(xin)
    ya, kv = A.forward_chunk(xin[:, :512], None, 0)
    yb, _ = A.forward_chunk(xin[:, 512:], kv, 512)
    d1 = (ya - yf[:, :512]).abs().max().item()
    d2 = (yb - yf[:, 512:]).abs().max().item()
    print(f'attn block3: chunk1 d={d1:.4g}, chunk2 d={d2:.4g}')
    dv1 = (ya - yf[:, :512]).abs().amax(-1)[0]
    dv2 = (yb - yf[:, 512:]).abs().amax(-1)[0]
    print('chunk1 profile 0/1/2/255/509-511:',
          [f'{dv1[i].item():.1e}' for i in (0, 1, 2, 255, 509, 510, 511)])
    print('chunk2 profile 0/1/2/255/509-511:',
          [f'{dv2[i].item():.1e}' for i in (0, 1, 2, 255, 509, 510, 511)])
