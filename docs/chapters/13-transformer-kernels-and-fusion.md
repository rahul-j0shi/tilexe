# Chapter 13: Transformer kernels and operator fusion

*You need: chapters 7, 10 and 12. Blueprint: section 6, phase 5 and the rest of phase 3.*

Matmul and GEMV are done. Every other piece of the layer is small and memory-bound, with little maths per byte. So the goal for each is high **GB/s**, and then **fusion**: merging neighbours so their data never makes a round trip to memory.

## A kernel for every piece

| Kernel | Computes | How the work is split |
| --- | --- | --- |
| RMSNorm | chapter 12's formula, per row | one work-group per row; sub-group reduction for the mean of squares, in fp32 |
| QK-norm | RMSNorm on each 128-wide head | one program per (token, head) |
| Softmax | online softmax along a row | one program per row; running max and sum in one pass |
| RoPE | rotate pairs in Q and K | elementwise over (token, head, pair); cos and sin from a precomputed table |
| Decode attention | one new query against the whole KV cache | one program per KV head, serving its 2 query heads; walk the cache in tiles with online softmax |
| Prefill attention | many queries at once, causal | one program per (head, query tile); loop over key tiles only up to the causal limit; K and V tiles in SLM |
| SwiGLU | `SiLU(gate) × up` | elementwise |
| Embedding gather | look up rows, dequantizing on the fly | one work-group per token |
| Residual add | `x + y` | elementwise |

Decode attention serves both query heads of a KV head in one program (chapter 12's GQA), so each cached K and V is read once for both. Even so, it reads the whole cache for every token, so its speed is set by cache bytes, not maths.

Prefill attention in this tiled, online-softmax form is the idea behind **flash attention**: never build the full table of scores, just keep a running result for each tile of queries.

![Every kernel the model needs, and what limits its speed](diagrams/13-kernel-map.drawio.svg)

## Fusion

Each separate kernel writes its result to memory for the next to read back, and each costs a launch (chapter 6). Fusion merges neighbours into one kernel:

| Fused kernel | Replaces | Launches saved per layer |
| --- | --- | --- |
| QKV projection | three matmuls (weights joined side by side) | 2 |
| QK-norm + RoPE + cache write | four small kernels | 3 |
| Output projection + residual | matmul, add | 1 |
| Gate and up + SwiGLU | two matmuls, one elementwise | 2 |
| Down projection + residual | matmul, add | 1 |

About 17 launches per layer become about 8; per token, about 480 become 230. You'll hand-write the fused kernels for the engine (chapter 18) and teach the compiler to fuse (chapter 15). For now, write each piece separately and correctly.

![Fusion: about 17 launches per layer become about 8](diagrams/13-fusion.drawio.svg)

## Write the spec first

Before coding each kernel, write its entry in `docs/kernel_specs.md` (template in blueprint section 6): inputs and shapes, which memory each tile lives in, the tunable sizes, the edge cases (size 1, sizes that aren't multiples of the tile, full context), the PyTorch reference and its tolerance, and whether it's graded in GFLOPS or GB/s. Ten minutes of writing saves an hour of debugging.

## Build: finish phase 3

Write the five remaining Triton kernels from chapter 8: softmax, RMSNorm, RoPE, decode attention and SwiGLU. They're the answer key for phase 5.

**Done when (phase 3 gate):** all eight Triton kernels pass their tests in the interpreter.

## Build: phase 5

1. Write each kernel in the table above in OpenCL.
2. Test each against PyTorch: attention at context lengths 1, 2, 127, 128, 129 and 2,048; softmax and RMSNorm with large values (±1,000).
3. Benchmark each and report GB/s against your bandwidth limit.

**Done when (phase 5 gate):** all pass their tolerance tests.

## Before you go on

- Why is decode attention memory-bound even though it computes dot products?
- What two costs does fusion save?
