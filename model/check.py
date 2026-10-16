# Model: HYBRID retention + local-attn (fixes recall weakness)
# 12 blocks: 9x retention O(n) + 3x sliding-window-512 SDPA (blocks 3,7,11)
# Still NO global n x n. Local 512x512 = 0.25MB per head, trivial.
# h_t = gate(x) * (gamma*h + k*v)  ~ Gated DeltaNet family
# 148M total. 768 dim. 12 heads retention, 8 heads local-attn.

D_MODEL = 768
N_LAYERS = 12
RETENTION_LAYERS = [0,1,2,4,5,6,8,9,10]  # 9x
LOCAL_ATTN_LAYERS = [3,7,11]  # 3x, window 512, SDPA (F.scaled_dot_product_attention)
N_HEADS_RET = 12
N_HEADS_ATTN = 8
WINDOW = 512
D_STATE = 128  # retention state per head
GAMMA_INIT = 0.98  # decay init, watch for blowup week 1-2
VOCAB = 32000

# MUST-PASS before train (fixes numerical drift):
# chunkwise-train vs recurrent-infer diff < 0.01 on 10 random seqs
# else DO NOT TRAIN (debug NaN, decay init, norm placement)
DRIFT_TOL = 0.01
STATE_NORM = "rmsnorm"  # after state update, prevents blowup

# PARAMS ~148M:
# embed 32000x768=24.5M + 12x(10M) = 144M + heads ~4M

# BASELINE for fair fight:
# SDPA transformer same 148M, same tokenizer, same data, same tokens seen
# Compare at equal tokens AND equal wall-clock
# Metric: held-out 10k ppl + code completion + 1M streaming memory test
# Retention wins ONLY if: O(1) infer + long-ctx proves out, NOT just ppl
