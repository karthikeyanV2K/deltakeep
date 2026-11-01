# DELTAKEEP-OMEGA - THE MEMORY-FIRST ARCHITECTURE
(an entirely new system: not a bigger transformer - a smaller brain in a living body)
2026-11-01

## WHY THE CURRENT PATH IS THE WRONG PATH (your call, and the math agrees)
Transformer-from-scratch buys knowledge with gradient steps over web-scale data:
  GPT-class = 13T tokens + $100M. Our quota = 2.5 sessions/week. Never converges.
OMEGA inverts it: weights learn only SKILLS (language, code, tool use, memory use).
Skills compress 100-1000x better than facts. FACTS live in an external store that
grows by WRITING. A new book = ingested in minutes with ZERO gradient steps.

## THE FIVE ORGANS

### 1. SKILL CORE (the only part we still train)  [300M - 1.5B]
Learns: language, code patterns, how to call tools, how to query memory, how to
self-check. NOT facts, NOT the world - those are Stone-1 physics (2-3 bits/param).
Candidates (decision gate):
  A. our 305m, finished to 36,610 + SFT/DPO      (already 31% trained, proven pipeline)
  B. RWKV-7-Goose-1.5B DAPT                       (5.6T tokens inherited FREE; same O(1) class)
  C. distilled small teacher (later, needs API/rental budget)
Then the LIFE INJECTION: SFT (instruction mix) + DPO/rejection-sampling.
  This is what turns the coma patient into a person. 1-2 Kaggle sessions. Mandatory.

### 2. KNOWLEDGE STORE (unbounded, zero-training growth)
Hybrid index over everything the user feeds: dense embeddings + BM25 + link graph.
Ingest a book / codebase / chat history = chunk -> embed -> link -> DONE.
New knowledge never touches gradients. Never forgets. Never re-trains.
Runs on CPU (bge-small/embeddinggemma class embedders - 3050 not even needed).

### 3. EPISODIC MEMORY - OUR FLAGSHIP RESEARCH CONTRIBUTION
DELTAKEEP's 16MB O(1) retention state = WORKING MEMORY (proved exact by parity).
"SLEEP CONSOLIDATION": periodically distill the rolling retention state into the
episodic store; on relevance, top-k readback into context.
  => working set stays O(1) forever, EFFECTIVE memory becomes unbounded.
  => directly fixes the NIAH hard truth (forgetting beyond ~1k tokens).
  => nobody ships this as a product; it is publishable and it is OURS.

### 4. REASONING LOOP (inference-time compute replaces parameter scale)
plan -> retrieve (store + episodic) -> act (tools: python exec, files, search)
-> verify -> retry. Quality from SEARCH + TOOLS + VERIFIERS, not from params.
This is the o1/R1 lesson: thinking longer beats training bigger - and thinking
is free at inference on a 3050; training bigger was never affordable for us.

### 5. ADAPTATION LAYER (test-time learning - "minimal book data" made literal)
Per-domain LoRA/TTT: hand the system ONE book / ONE repo -> 10 minutes of
gradient steps on the 3050 (6GB fits QLoRA on <=1B cores) -> domain fluency.
Adapter files hot-swap per project; base weights never move (no forgetting).

## RUNTIME
Rust (candle) engine (DESIGN.md) + Ollama-class quantization on the RTX 3050 6GB.
System total VRAM: core 0.6-3GB (Q4) + working state 16MB + tools. Fits.

## WHAT THIS SYSTEM IS NOT (hard truths for OMEGA itself)
- Not GPT-6. It is frontier-CLASS BEHAVIOR per byte: right answers via memory +
  tools + verification, not via trillion-param world modeling.
- Latency: agentic answers take seconds (multi-step), not milliseconds.
- The skill core still needs real pretraining-level competence: we INHERIT it
  (RWKV-7) or finish ours (305m). There is no free lunch on language skill.
- Retrieval is garbage-in-garbage-out: chunking/embedding quality matters (solved
  components, but engineering).
- TTT on 6GB = LoRA-scale only; adapter isolation required (forgetting risk).
- It is a SYSTEM (6 moving parts), not a single model file: more integration work,
  but every part is either already built (retention core, chain pipeline, parity
  proof, Rust design) or a solved component we assemble.

## WHAT WE KEEP FROM THE JOURNEY (nothing wasted)
- gated delta-rule retention core = organ #3 working memory (parity PROVEN)
- Kaggle chain pipeline + hardening = how we train the core
- NIAH harness = the eval that will prove episodic memory works
- Rust DESIGN.md = organ #5 runtime
- every scar in the journey log = the reason this design exists

## BUILD ORDER (cheapest life first)
P0  chain rebuild -> session 5 (resume 11,500, fixed code)          [NOW, pending go]
P1  finish 305m (core candidate A) + corpus v2 SKILLS-ONLY on
    Kaggle CPU (code + instructions, 300-800M tokens - NOT web facts)
P2  LIFE INJECTION: SFT + DPO on the best core                      [1-2 sessions]
P3  Knowledge Store + agentic loop (python: faiss + tool runner)    [local, 3050]
P4  EPISODIC MEMORY prototype (consolidation + readback + NIAH proof) [flagship]
P5  Rust runtime integration + q4                                   [DESIGN.md phases]

## THE PITCH (one line)
A brain-stem-sized network that never stops learning, because learning means
writing to memory - not retraining the universe.
