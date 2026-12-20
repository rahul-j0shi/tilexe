# Chapter 10: Optimizing matmul and GEMV

*You need: chapters 4–7 and 9. Blueprint: sections 6 and 7, phase 4.*

This is where you learn GPU optimisation for real. You'll write matmul seven times, each version adding **one** idea, and measure what each idea buys. That sequence is the **ladder**. Later your compiler must reach the best rung on its own, so every step here is groundwork for chapters 14 and 15.

## The matmul ladder

| Rung | Idea | From chapter |
| --- | --- | --- |
| v0 | **Naive:** one work-item per output, reading straight from global memory | 2, 4 |
| v1 | **Work-group tiling:** 16 × 16 tiles of A and B staged in SLM, with barriers | 7 |
| v2 | **Register blocking:** each work-item computes a 4 × 4 block of outputs in registers, so each value it loads is used 4 times | 5 |
| v3 | **Sub-group mapping:** fix the sub-group size (`intel_reqd_sub_group_size`), then use **block reads** (one wide read shared by all lanes) and **shuffles** (handing a value to another lane without touching memory) | 3 |
| v4 | **Vector loads, unrolling, prefetch:** read 4 numbers per load (`float4`), **unroll** the inner loop (write its body out several times, so less time goes on loop bookkeeping), and fetch the next tile early | 5, 7 |
| v5 | **fp16 storage, fp32 totals** | 9 |
| v6 | **int8 weights**, dequantized in registers | 9 |
| v7 | *(stretch)* int8 × int8 with `dot_acc_sat` (**DP4A**) | 3, 9 |

Rung v0 is chapter 2's definition, written as a kernel. Launch it with a global size of (N, M), so each work-item owns one (column, row) of C:

```c
__kernel void matmul_v0(__global const float* A, __global const float* B,
                        __global float* C, int M, int N, int K) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (row >= M || col >= N) return;          // the grid may be rounded up
    float acc = 0.0f;
    for (int k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];  // row-major indexing, chapter 2
    C[row * N + col] = acc;
}
```

Rules for climbing:

- Change one thing per rung, so you know what helped.
- Keep every old rung. Each is both a speed baseline and a correctness check for the next.
- Plot GFLOPS for every rung and place each as a dot on your roofline.

![The matmul ladder: one new idea per rung, measured each time](diagrams/10-matmul-ladder.drawio.svg)

![Register blocking: one work-item computes a 4 × 4 block of C](diagrams/10-register-blocking.drawio.svg)

On NVIDIA hardware the top rung would be "use Tensor Cores". Iris Xe has none, so the summit is many plain **FMA** instructions (fused multiply-add: `a × b + c` in one step), spread well across registers.

## The GEMV ladder

GEMV is memory-bound (chapter 6), so the goal changes: get as close as you can to your measured bandwidth, and report **GB/s**, not GFLOPS.

1. **Naive:** one work-item per output.
2. **Coalesced rows:** neighbouring work-items read neighbouring weights of the same row.
3. **Sub-group reduction:** the lanes each sum part of a row, then combine their partial sums with sub-group operations instead of SLM.
4. **fp16 and int8:** fewer bytes per weight, so more weights per second at the same GB/s.

Bytes counted: weight bytes + scale bytes + vector bytes.

![GEMV: a sub-group shares one row, then adds up its partial sums](diagrams/10-gemv-subgroup.drawio.svg)

## What to test on

Square sizes 256 to 2048, **and** the model's real shapes from blueprint section 6, such as K = 1024 → N = 3072 (gate) and 3072 → 1024 (down) for Qwen3-0.6B. Real shapes are rarely square, and that changes which version wins.

## Build: phase 4

1. Write v0 to v6 (v7 if time allows) as `.cl` files in `opencl_handwritten/`, each with a small Python driver like chapter 4's host program.
2. Write the four GEMV versions.
3. Test each against PyTorch fp32 (aligned, non-aligned, size 1).
4. Benchmark every shape, plot GFLOPS and GB/s, and place every version on the roofline.

**Done when (phase 4 gate):** your best matmul reaches 50% of your measured fp32 peak.
**Gate G3 (the minimum):** 30% of peak before you start the compiler. Below that, check sub-group size, bank conflicts and register pressure one at a time. A compiler aimed at a kernel you don't understand has nothing to aim at.

## Before you go on

- Which rung reuses data in registers, and which in SLM?
- Why is GEMV graded in GB/s and matmul in GFLOPS?
