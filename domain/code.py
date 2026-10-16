# Domain: CODE-ONLY LoRA + pytest gate (fixes bias amplification + liability)
# NO medical. Dropped entirely. 150M medical = harm.
# STaR self-improve works at 7B+, at 150M ONLY code with brutal verifier works.

BASE_FROZEN = "nf4"  # 80MB, double-quant
ADAPTER = "lora-r16-a32"  # 8MB per domain, fp16 trainable
REPLAY_GENERIC = 0.05  # 5% generic replay, no catastrophic forgetting
RANK = 16
ALPHA = 32
DROPOUT = 0.05

# SELF-LOOP (code only):
# 1. GENERATE 1000 code answers itself overnight (1.5GB VRAM, batch 1)
# 2. FILTER pytest only: keep if tests pass (expect 5-15% pass at 150M)
#    fact/memory? check BM25/Role, keep if cited. Else HAM error memory.
#    NO human vibe check. NO medical/facts loop (poisons itself).
# 3. RETRAIN adapter on own good outputs only
# 4. REPEAT. If pass rate <5% two rounds -> STOP loop, data too hard.

PYTEST_GATE = True  # mandatory
MIN_PASS_RATE = 0.05
MAX_ROUNDS = 5
REPLAY_EVERY_ROUND = True

# VRAM Stage2: 80+50+200+1500 = 1.8GB = 5 adapters at once on 6GB
