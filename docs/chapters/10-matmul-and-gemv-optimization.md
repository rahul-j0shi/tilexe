# Chapter 10: Optimizing matmul and GEMV

**Prerequisites:** chapters 4 (OpenCL), 5 (memory places), 6 (roofline), 7 (tiles), 9 (fp16, int8).
**Blueprint coverage:** section 6 (K1, K2, model shapes), section 7 (CUDA to Iris Xe table), phase 4.

This is where you learn GPU optimisation for real. You'll write matmul seven times (eight with the stretch rung), each version adding **one** idea, and measure what each idea buys. That sequence is the **ladder**. Later your compiler must reproduce the best rung automatically, so understanding each step here is the foundation for chapters 14–16.

## The matmul optimization ladder

| Rung | Idea | Chapter it comes from |
| --- | --- | --- |
| v0 | **Naive:** one work-item per output element, reads straight from global memory | 2, 4 |
| v1 | **Work-group tiling:** 16×16 tiles of A and B staged in SLM, with barriers | 7 |
| v2 | **Register blocking:** each work-item computes a 4×4 block of outputs in registers, so each value it loads is used 4 times | 5 |
| v3 | **Sub-group mapping:** fix the sub-group size (`intel_reqd_sub_group_size`), then use **block reads** (one wide read shared by the lanes) and **shuffles** (pass a value to another lane without memory) | 3 |
| v4 | **Vector loads, unrolling, prefetch:** read 4 numbers per load (`float4`), **unroll** the inner loop to cut loop bookkeeping, and fetch the next tile early | 5, 7 |
| v5 | **fp16 storage, fp32 accumulation** | 9 |
| v6 | **int8 weights**, dequantized in registers | 9 |
| v7 | *(stretch)* int8 × int8 with `dot_acc_sat` (**DP4A**) | 3, 9 |

Rung v0 is chapter 2's definition written as an OpenCL kernel. Launch it with a global size of (N, M), so each work-item gets one (column, row) of C:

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

Each later rung starts from the one before and changes one thing.

Rules for climbing:

- Change one thing per rung, so you know what helped.
- Keep every old rung. It's both a speed baseline and a correctness check for the next one.
- Plot GFLOPS for each rung and put each as a dot on your roofline.

![The matmul ladder: one new idea per rung, measured each time](diagrams/10-matmul-ladder.drawio.svg)

![Register blocking: one work-item computes a 4 × 4 block of C](diagrams/10-register-blocking.drawio.svg)

## Why there is no matrix-unit rung

On NVIDIA, the top rung would be "use Tensor Cores". Iris Xe has none, so the best you can do is many plain fused multiply-adds (**FMA**: multiply and add in one instruction) spread well across registers. Chapter 20 shows the Tensor Core version on the T4 for contrast.

## The GEMV optimization ladder

GEMV is memory-bound (chapter 6), so the goal is different: get as close as possible to your measured **bandwidth**, and report **GB/s**, not GFLOPS.

1. **Naive:** one work-item per output element.
2. **Coalesced row reads:** neighbouring work-items read neighbouring weights of the same row.
3. **Sub-group reduction:** the lanes each sum part of a row, then combine their partial sums with sub-group operations instead of SLM.
4. **fp16 and int8 versions:** fewer bytes per weight, so more weights per second at the same GB/s.

Bytes counted for GB/s: weight bytes + scale bytes + vector bytes.

![GEMV: a sub-group shares one row, then adds up its partial sums](diagrams/10-gemv-subgroup.drawio.svg)

## Test shapes

Square sizes 256 to 2048, **and** the model's real shapes (from blueprint section 6), e.g. for Qwen3-1.7B: K = 2048 → N = 6144 (gate), 6144 → 2048 (down). Real shapes are often not square, and that changes which version wins.

## Build: phase 4

1. Write v0 to v6 (v7 if time allows) as `.cl` files in `opencl_handwritten/`, each with a small Python driver: a script like chapter 4's host program that builds the kernel, runs it and checks the answer.
2. Write the four GEMV variants.
3. Test each against PyTorch fp32 (aligned, non-aligned, size 1).
4. Benchmark on all shapes; plot GFLOPS (matmul) and GB/s (GEMV); place every variant on the roofline.

**Done when (phase 4 gate):** best matmul ≥ 50% of your measured fp32 peak.
**Gate G3 (the minimum):** at least 30% of peak before you start the compiler. If not, check sub-group size, bank conflicts and register pressure one at a time. A compiler aimed at a kernel you don't understand has nothing to match.

## Review questions

- Which rung reuses data in **registers**, and which in **SLM**?
- Why is GEMV graded in GB/s while matmul is graded in GFLOPS?
