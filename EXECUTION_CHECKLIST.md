# EXECUTION CHECKLIST — DELTAKEEP OMEGA

**Status as of 2026-11-21**

## ✅ VERIFIED READY

| Component | Status | Evidence |
|---|---|---|
| 7-gate numerical validator | **GO TRAIN** | `model/check_real.py` — all 7 PASS |
| Digit-atom tokenizer | **PASS** | `data/tokenizer_digit.py --verify` → 0 offenders, perfect roundtrip |
| Kaggle inventory script | **WORKS** | `scripts/kaggle_inventory.py` — 4 accounts, 120h fresh |
| Append-only ledger | **WORKS** | `scripts/ledger.py` — write + read verified |
| MASTER_PLAN.md | **WRITTEN** | `MASTER_PLAN.md` — 11 phases, pre-registered gates |
| LEDGER.md | **WRITTEN** | `docs/LEDGER.md` — honest verdicts with 4 states |
| All 4 repos | **SYNCED** | 0 unpushed commits, 0 real diffs (CRLF only) |

---

## 🎯 THE NEXT 3 ACTIONS (start these in order)

### 1. RESOLVE CHAIN STATE (30 min, local)
```bash
# The chain dataset family-acc1/deltakeep-chain-v18 returns 403 from ALL 4 accounts.
# Three possibilities (MASTER_PLAN.md §4.0.1):
# A) Dataset deleted/renamed → rebuild corpus (Phase 1, free CPU)
# B) Collaborator revoked → re-add karthikeyanv2k as collaborator (minutes)
# C) Only in kernel output → pull with `kaggle kernels output`
cd X:\Ai\Temp\deltakeep
python scripts/kaggle_inventory.py --datasets deltakeep-chain-v18
# If still 403, try re-adding collaborator from the family-acc1 account web UI.
# Document the resolution in docs/CHAIN_STATE.md
```

### 2. LAUNCH CORPUS v3 (4 h, FREE Kaggle CPU)
```bash
# Phase 1 — the corpus rebuild. No GPU needed.
# Data sources (MASTER_PLAN.md §1.1):
#   FineWeb-Edu (40%) + Stack-smol/Python (25%) + Wikipedia (10%)
#   + Instruction pairs (15%) + TinyStories (10%) + Drill blocks (~15% of mix)
# Write data/build_v3.py first (local), then kick off on all 4 accounts in parallel:
#   Account 1 (main): FineWeb-Edu download + tokenize
#   Account 2 (acc1): Stack-smol Python corpus
#   Account 3 (acc3): Wikipedia + instruction pairs
#   Account 4 (acc4): TinyStories + drill blocks
# Each account writes its own shard; final join on one account.
```

### 3. FIRE SFT (Phase 2A — the unlock)
```bash
# The moment corpus v3 lands, SFT on the 305M (or 120M A2 champion) on main account.
# MASTER_PLAN.md §2.2 spec:
#   LOSS: CE over COMPLETION only (prompt masked to -100)
#   REPLAY: 10% generic pretrain (anti-forgetting — proven in domain/dapt.py)
#   LR: 1e-4, cosine, warmup 100, ~4000 steps ≈ 131M SFT tokens
#   BAR: instruction-follow +10 pts, generic loss ≤ +0.15 nats
# Write train/sft.py (local), then:
#   python -m kaggle kernels push -p X:\Ai\Temp\deltakeep karthikeyanv2k/dk-sft
#   python -m kaggle kernels push -p X:\Ai\Temp\deltakeep family-acc1/dk-dpo
```

---

## 📋 THE GATE LADDER (run these BEFORE spending GPU)

```bash
# G0  7-gate validator          model/check_real.py              (5 min, 7/7 PASS)
# G0b O(1) parity               eval/o1_parity.py                (10 min, all green)
# G0c Corpus v3 leak check      data/check.py on train_u16.bin   (20 min CPU)
# G0d Digit-atom assertion      data/tokenizer_digit.py --verify (1 s, PASS)
# G0e Seat-address parity       (not yet ported)                 (5 min local)
# G1  SFT improves instruction  +10 pts, generic ≤ +0.15 nats    (1 session)
# G2  DPO improves over SFT     +5 pts, generic ≤ +0.05 nats     (1 session)
# G3  Number precision          call_exact ≥85%, add3 ≥5/7, transposition <5%  (1 session)
# G4  NIAH memory               itp ≥1.0 @ 4k, ≥0.5 @ 16k        (1 session)
# G5  Behaviour bench           7/7 answerable, 5/5 traps refused (local)
# G6  Tool loop live            call_exact ≥85% with interception (1 session)
# G7  Rust parity               logits within envelope           (local)
# G8  Rust throughput           200+ tok/s q4, ≤2 GB VRAM        (local)
```

---

## 🔑 KEY NUMBERS TO REMEMBER

| Number | Meaning |
|---|---|
| **120 h** | Total fresh GPU quota (4 × 30 h, resets 2026-11-28) |
| **0.48/digit** | The measured precision wall (compounds to ~5% per 4-digit number) |
| **31.1% → 53.1%** | Digit identity gain from atomization (dfvm v17a) |
| **seat_scale = 0.9910** | Seat-address learned and kept (dfvm v17b) |
| **17 → 25/42** | Drills-as-data lever (dfvm A2 control) |
| **0.625 fresh routing** | DFVM pointer at real dims, 2,400× chance (dfvm Part 7) |
| **0.102 nats @ 900 tok** | Current NIAH itp — target >1.0 @ 4k (Phase 4) |
| **GAMMA_HI 0.999 → 0.9999** | 10× retention half-life (one line change) |
| **0.08 KB/tok flat** | O(1) state at 1M tokens (already proven) |
| **0 hallucinations** | AFOT-Ai benchmark (consensus + refusal) |

---

## 🚫 WHAT WE WILL NOT DO (anti-goals)

- ❌ Train a bigger model (120 h ≠ 0.6B clean run)
- ❌ Scratchpad/CoT math data (dfvm v13: 1/42 → 1/42)
- ❌ Digit-SPLIT-with-spaces (dfvm v14A: 0/42, worse)
- ❌ DFVM pointer in mainline (A2 control matched it)
- ❌ Q2 quantisation (Q4 floor — Q2 kills small models)
- ❌ New gates to explain failures (dfvm: "no more gates invented")
- ❌ Deleting code (archive in `parked/`, don't delete)

---

## 📁 FILES THAT EXIST NOW

```
X:\Ai\Temp\deltakeep\
├── MASTER_PLAN.md              ← THE PLAN
├── docs/
│   ├── LEDGER.md               ← honest verdicts (4 states)
│   └── CHAIN_STATE.md          ← (write after step 1)
├── scripts/
│   ├── kaggle_inventory.py     ← Kaggle probe (WORKS)
│   └── ledger.py               ← append-only run ledger (WORKS)
├── data/
│   ├── tokenizer_digit.py      ← digit-atom tokenizer (PASS, verified)
│   └── build_v3.py             ← (write next)
├── model/
│   ├── check_real.py           ← 7 gates (GO TRAIN)
│   ├── retention.py            ← core math (do not touch)
│   └── ...
├── eval/
│   ├── o1_parity.py            ← O(1) proof
│   ├── niah.py                 ← NIAH harness
│   └── ...
├── train/
│   ├── loop.py                 ← pretrain (unchanged)
│   ├── sft.py                  ← (write next)
│   └── dpo.py                  ← (write next)
└── rust-engine/DESIGN.md       ← Rust port spec (phases 0-3)
```

---

**One brain. O(1) memory. Verified tools. Honest refusals. No ceremony.**

*Start with step 1 — resolve the chain state. Everything else waits on it.*