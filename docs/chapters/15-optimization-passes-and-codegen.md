# Chapter 15: Optimization passes and code generation

**Prerequisites:** chapters 10 (the ladder), 13 (fusion), 14 (IR, lowering).
**Blueprint coverage:** section 7 (pass pipeline, code generation and caching, scope limits), phase 7.

Chapter 14's compiler is correct but slow, like matmul v0. A **pass** is one step that reads the IR and rewrites it into something better. Chain them, and the compiler climbs the same ladder you climbed by hand in chapter 10, automatically.

## Pass pipeline

Each one is tied to a rung or idea you already know.

| # | Pass | What it does | You did this by hand in |
| --- | --- | --- | --- |
| 1 | Verify | check shapes, dtypes, memory spaces | ch. 14 |
| 2 | Infer shapes | work out every tile's shape through broadcasts and reductions | new |
| 3 | Fold and clean | compute constants now (`64*2` → `128`), remove repeated and unused work | new |
| 4 | Fuse | merge elementwise steps into the end of `tile_dot` or `tile_reduce`; merge dequantization into `tile_load` | ch. 13, matmul v6 |
| 5 | Assign layout | decide the work-group shape, sub-group size and per-work-item register block for each tile | v2, v3 |
| 6 | Place memory | choose which tiles go through SLM; insert barriers; pad to avoid bank conflicts | v1 |
| 7 | Map sub-groups | use block reads and shuffles for aligned loads | v3 |
| 8 | Unroll and vectorize | unroll inner loops; use `float4`/`half8` loads | v4 |
| 9 | Select instructions | FMA for floats; `dot_acc_sat` (DP4A) for int8 | v7 |
| 10 | Emit OpenCL C | print the final source, the same way every time | every rung |

**Layout** is the key new word: the rule that says which work-item holds which elements of a tile. Picking it well is most of what makes a tile compiler good. Triton has the same step inside its own compiler.

![The pass pipeline climbs the ladder you climbed by hand](diagrams/15-pass-pipeline.drawio.svg)

## Pass switches and ablation

Each pass can be turned off (`TILEXE_DISABLE_PASSES=fuse,slm`). Turning one off and measuring the slowdown is called an **ablation**. It tells you, in numbers, what each idea is worth, and becomes one of your best charts.

![Ablation: switch off one pass, measure what it was worth](diagrams/15-ablation.drawio.svg)

## Pass testing

- **Golden files:** save the matmul IR before and after each pass. If a pass changes its output unexpectedly, the test fails.
- **Same answer:** the kernel's output must be identical (within tolerance) with each pass on or off.
- **Deterministic:** the same IR must produce byte-for-byte the same OpenCL text, every time.
- **Race check** (for SLM): run each kernel 100 times and compare; also deliberately remove a barrier and confirm the test catches it.

## Code generation and caching

- One OpenCL source per combination of tile sizes and dtypes, named from them (`matmul_f16_BM64_BN64_BK16`).
- The driver compiles it the first time (JIT). The runtime from chapter 4 saves the compiled result on disk, keyed by a hash of the source, build options, device name and driver version, so the next run starts instantly.
- Debug switches let you print the IR and the OpenCL (`TILEXE_DUMP_IR=1`, `TILEXE_DUMP_CL=1`) or skip the cache.

![Compile once, then load from disk](diagrams/15-kernel-cache.drawio.svg)

## Scope control

The biggest risk to this project is the compiler growing forever. The blueprint's limits: one device, fixed tile shapes, only the ops Qwen3 needs. Get the **vertical slice** (matmul, softmax, RMSNorm) fully working first. Any kernel the compiler can't produce yet stays hand-written: the engine keeps using your OpenCL version of it (chapter 17's `opencl` backend), and the report says so.

## Build: phase 7

Implement the passes in order, with switches and golden-file tests, starting from matmul.

**Done when (phase 7 gate):** generated matmul ≥ 80% of your best hand-written one.
**Gate G4 (the minimum):** at least 60%. If not, freeze the compiler as a prototype, keep the engine on your hand-written kernels, and report the measured gap.

![Phase 7 gates: generated matmul against your best hand-written one](diagrams/15-phase7-gates.drawio.svg)

## Review questions

- Which pass corresponds to matmul rung v1? Which to v3?
- What does an ablation tell you that a single benchmark can't?
