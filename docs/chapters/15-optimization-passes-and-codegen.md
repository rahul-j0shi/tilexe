# Chapter 15: Optimization passes and code generation

*You need: chapters 10, 13 and 14. Blueprint: section 7, phase 7.*

Chapter 14's compiler is correct but slow, like matmul v0. A **pass** is one step that reads the IR and rewrites it into something better. Chain the right passes and the compiler climbs, on its own, the ladder you climbed by hand.

## The pipeline

| # | Pass | What it does | Your hand-written version |
| --- | --- | --- | --- |
| 1 | Verify | check shapes, dtypes, memory spaces | chapter 14 |
| 2 | Infer shapes | work out every tile's shape through broadcasts and reductions | new |
| 3 | Fold and clean | compute constants now (`64*2` → `128`); remove repeated and unused work | new |
| 4 | Fuse | fold elementwise steps into the end of `tile_dot` or `tile_reduce`; fold dequantization into `tile_load` | v6, and chapter 13's fusion plan |
| 5 | Assign layout | choose the work-group shape, sub-group size and per-work-item register block for each tile | v2, v3 |
| 6 | Place memory | choose which tiles go through SLM; insert barriers; pad to avoid bank conflicts | v1 |
| 7 | Map sub-groups | block reads and shuffles for aligned loads | v3 |
| 8 | Unroll and vectorize | unroll inner loops; read 4 or 8 numbers at once (`float4`, `half8`) | v4 |
| 9 | Select instructions | FMA for floats, `dot_acc_sat` (DP4A) for int8 | v7 |
| 10 | Emit OpenCL C | print the final source, identically every time | every rung |

**Layout**, the rule for which work-item holds which elements of a tile, is the heart of it. Choosing layouts well is most of what makes a tile compiler good; Triton has the same step inside its own compiler.

![The pass pipeline climbs the ladder you climbed by hand](diagrams/15-pass-pipeline.drawio.svg)

## What each pass is worth

Every pass has an off switch (`TILEXE_DISABLE_PASSES=fuse,slm`). Turning one off and measuring the slowdown is an **ablation**, and it puts a number on what each idea is worth. It makes one of your best charts.

![Ablation: switch off one pass, measure what it was worth](diagrams/15-ablation.drawio.svg)

## Testing passes

- **Golden files:** the matmul IR before and after each pass; an unexpected change fails the test.
- **Same answer:** output must match, within tolerance, with each pass on or off.
- **Deterministic:** the same IR must produce byte-for-byte identical OpenCL, every time.
- **Race check:** for kernels using SLM, run 100 times and compare; then delete a barrier on purpose and confirm the test catches it.

## Code generation

Each combination of tile sizes and dtypes gets its own OpenCL source, named after them (`matmul_f16_BM64_BN64_BK16`). The runtime from chapter 4 compiles it once and caches the result on disk, so later runs start instantly. Debug switches print the IR and the OpenCL (`TILEXE_DUMP_IR=1`, `TILEXE_DUMP_CL=1`) or skip the cache.

![Compile once, then load from disk](diagrams/15-kernel-cache.drawio.svg)

## Keeping the compiler small

The biggest risk to this project is a compiler that grows forever. Its limits: one device, fixed tile shapes, only the operations Qwen3 needs. Take a **vertical slice** (matmul, softmax, RMSNorm) all the way through first. Anything the compiler can't produce yet stays hand-written: the engine keeps using your OpenCL version (chapter 17), and the report says so.

## Build: phase 7

Implement the passes in order, with switches and golden-file tests, starting from matmul.

**Done when (phase 7 gate):** the generated matmul reaches 80% of your best hand-written one.
**Gate G4 (the minimum):** 60%. Below that, freeze the compiler as a prototype, keep the engine on your hand-written kernels, and report the gap.

![Phase 7 gates: generated matmul against your best hand-written one](diagrams/15-phase7-gates.drawio.svg)

## Before you go on

- Which pass matches matmul rung v1? Which matches v3?
- What does an ablation tell you that a single benchmark can't?
