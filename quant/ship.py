# Quant ship: NF4 + Q4 FLOOR (fixes quant stacking death)
# Losses compound: bf16->NF4 small, NF4->Q4 small, Q4->Q2_K BIG at 150M
# Tiny models have no redundancy. Q2_K student = noticeably dumber.
# Floor = Q4 everywhere. Q2 only for fun. 50M-INT4 distill = toy-of-toy, skip ship.

BASE_EXPORT = "nf4-double-quant"  # 80MB
SHIP = "q4_k_m"  # ~90MB for 150M, fast on 3050 + CPU
SHIP_CPU = "q4_k_m"  # same, i5 runs it
# SHIP_Q2 = dropped (quality floor)
# DISTILL_50M_INT4 = experiment only, do not ship

CALIBRATE = 128  # domain samples for GPTQ/AWQ 3-bit experiment (optional, not ship)
SMOOTHQUANT = "w8a8"  # move outliers weights-side, optional infer boost
PAGED_OPT = True  # spill spikes to CPU 16GB, prevents WDDM OOM
INFER_SERVER = "hand-rolled"  # NO llama.cpp (won't load custom hybrid), own loader
