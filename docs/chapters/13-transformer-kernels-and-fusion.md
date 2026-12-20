# Chapter 13: Transformer kernels and operator fusion

**Prerequisites:** chapters 7 (reductions, fusion), 10 (sub-group reduction), 12 (what each piece computes).
**Blueprint coverage:** section 6 (K3–K13, fusion plan), phase 5, and the rest of phase 3.

Chapter 12 listed every piece of a layer. Matmul and GEMV are done (chapter 10). Everything else is small and **memory-bound**: little maths per byte. So the goal for each is high **GB/s**, and later, fusing them into neighbours so their data never makes a round trip to memory.

## Kernel catalog and work-group mapping

| Kernel | Computes | How to split the work |
| --- | --- | --- |
| RMSNorm | chapter 12 formula, per row | one work-group per row; sub-group reduction for the mean of squares, in fp32 |
| QK-norm | RMSNorm on each 128-wide head | one program per (token, head) |
| Softmax | online softmax along a row | one program per row; running max and sum in a single pass |
| RoPE | rotate pairs in Q and K | elementwise over (token, head, pair); cos and sin precomputed in a table |
| Decode attention | one new query against the whole KV cache | grid over (KV head, its 2 query heads); walk the cache in tiles with online softmax |
| Prefill attention | many queries at once, causal | grid over (head, query tile); loop over key tiles only up to the causal limit; K and V tiles in SLM |
| SwiGLU | `SiLU(gate) × up` | elementwise |
| Embedding gather | look up rows, dequantizing on the fly | one work-group per token |
| Residual add | `x + y` | elementwise |

"Grid over (KV head, its 2 query heads)" means one program instance per KV head, handling the two query heads that share it (chapter 12's GQA), so each cached K and V is read once for both.

Prefill attention in this tiled, online-softmax form is the idea behind **flash attention**: never build the full table of scores, just keep a running result per query tile.

Decode attention reads the whole KV cache for every token, so its speed is set by KV cache bytes, not by maths.

![Every kernel the model needs, and what limits its speed](diagrams/13-kernel-map.drawio.svg)

## Operator fusion

Each separate kernel writes its result to memory and the next one reads it back. Each one also costs a launch (chapter 6). **Fusion** merges neighbours into one kernel:

| Fused kernel | Replaces | Launches saved per layer |
| --- | --- | --- |
| QKV projection | three matmuls (weights joined side by side) | 2 |
| QK-norm + RoPE + cache write | four small kernels | 3 |
| Output projection + residual | matmul, add | 1 |
| Gate and up + SwiGLU | two matmuls, one elementwise | 2 |
| Down projection + residual | matmul, add | 1 |

About 17 launches per layer become about 8. Per token: ~480 → ~230. You'll write the fused kernels by hand for the engine (chapter 18) and teach the compiler to do it (chapter 15). For now, write them separately and correctly.

![Fusion: about 17 launches per layer become about 8](diagrams/13-fusion.drawio.svg)

## Kernel specifications

Blueprint section 6 has a template for `docs/kernel_specs.md`. Before coding each kernel, write down: its inputs and shapes, which memory space each tile lives in, the tunable sizes, the edge cases (size 1, non-multiple sizes, full context), the PyTorch reference and its tolerance, and whether it's graded in GFLOPS or GB/s. Ten minutes of writing saves an hour of debugging.

## Build: finish phase 3

Write the five remaining Triton references from chapter 8: softmax, RMSNorm, RoPE, decode attention and SwiGLU. They become the answer key for the OpenCL versions in phase 5.

**Done when (phase 3 gate):** all eight Triton kernels pass their tests in the interpreter.

## Build: phase 5

1. Write each kernel in the catalog above in OpenCL.
2. Test each against PyTorch (attention at context lengths 1, 2, 127, 128, 129 and 2,048; softmax and RMSNorm with large values ±1,000).
3. Benchmark each and report GB/s against your bandwidth ceiling.

**Done when (phase 5 gate):** all pass their tolerance tests.

## Review questions

- Why is decode attention memory-bound even though it does dot products?
- What two costs does fusion save?
