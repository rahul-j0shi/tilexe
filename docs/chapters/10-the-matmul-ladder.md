# Chapter 10: The matmul and GEMV ladders

**You need:** chapters 4 (OpenCL), 5 (memory places), 6 (roofline), 7 (tiles), 9 (fp16, int8).
**Serves blueprint:** section 6 (K1, K2, model shapes), section 7 (CUDA to Iris Xe table), phase 4.

This is where you learn GPU optimisation for real. You'll write matmul eight times, each version adding **one** idea, and measure what each idea buys. That sequence is the **ladder**. Later your compiler must reproduce the best rung automatically, so understanding each step here is the foundation for chapters 14–16.

## The matmul ladder

| Rung | Idea | Chapter it comes from |
| --- | --- | --- |
| v0 | **Naive:** one work-item per output element, reads straight from global memory | 2, 4 |
| v1 | **Work-group tiling:** 16×16 tiles of A and B staged in SLM, with barriers | 7 |
| v2 | **Register blocking:** each work-item computes a small block (e.g. 4×4) of outputs, keeping it in registers. Each value it loads is reused 4 times in its own hands | 5 |
| v3 | **Sub-group mapping:** fix the sub-group size (`intel_reqd_sub_group_size`), use sub-group **block reads** (one wide read shared by the lanes) and **shuffles** (pass a value to a neighbouring lane without memory) | 3 |
| v4 | **Vector loads, unrolling, prefetch:** read `float4` (4 numbers in one load); **unroll** the inner loop (write it out several times so the GPU spends less time on loop bookkeeping); fetch the next tile early | 5, 7 |
| v5 | **fp16 storage, fp32 accumulation** | 9 |
| v6 | **int8 weights**, dequantized in registers | 9 |
| v7 | *(stretch)* int8 × int8 with `dot_acc_sat` (**DP4A**) | 3, 9 |

Rules for climbing:

- Change one thing per rung, so you know what helped.
- Keep every old rung. It's both a speed baseline and a correctness check for the next one.
- Plot GFLOPS for each rung and put each as a dot on your roofline.

![The matmul ladder: one new idea per rung, measured each time](diagrams/10-matmul-ladder.drawio.svg)

![Register blocking: one work-item computes a 4 × 4 block of C](diagrams/10-register-blocking.drawio.svg)

## Why there's no "use the matrix unit" rung

On NVIDIA, the top rung would be "use Tensor Cores". Iris Xe has none, so the best you can do is many plain fused multiply-adds (**FMA**: multiply and add in one instruction) spread well across registers. Chapter 20 shows the Tensor Core version on the T4 for contrast.

## The GEMV ladder (M = 1, for generating text)

GEMV is memory-bound (chapter 6), so the goal is different: get as close as possible to your measured **bandwidth**, and report **GB/s**, not GFLOPS.

1. **Naive.**
2. **Coalesced row reads:** neighbouring work-items read neighbouring weights of the same row.
3. **Sub-group reduction:** the lanes each sum part of a row, then combine their partial sums with sub-group operations instead of SLM.
4. **fp16 and int8 versions:** fewer bytes per weight, so more weights per second at the same GB/s.

Bytes counted for GB/s: weight bytes + scale bytes + vector bytes.

![GEMV: a sub-group shares one row, then adds up its partial sums](diagrams/10-gemv-subgroup.drawio.svg)

## Which shapes to test

Square sizes 256 to 2048, **and** the model's real shapes (from blueprint section 6), e.g. for Qwen3-1.7B: K = 2048 → N = 6144 (gate), 6144 → 2048 (down). Real shapes are often not square, and that changes which version wins.

## Build: phase 4

1. Write v0 to v6 (v7 if time allows) as `.cl` files with Python drivers in `opencl_handwritten/`.
2. Write the four GEMV variants.
3. Test each against PyTorch fp32 (aligned, non-aligned, size 1).
4. Benchmark on all shapes; plot GFLOPS (matmul) and GB/s (GEMV); place every variant on the roofline.

**Done when (phase 4 gate):** best matmul ≥ 50% of your measured fp32 peak.
**Gate G3:** at least 30% of peak before you start the compiler. If not, check sub-group size, bank conflicts and register pressure one at a time. A compiler aimed at a kernel you don't understand has nothing to match.

## Check yourself

- Which rung reuses data in **registers**, and which in **SLM**?
- Why is GEMV graded in GB/s while matmul is graded in GFLOPS?
