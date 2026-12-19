# Chapter 20: Triton on NVIDIA Tensor Cores

**Prerequisites:** chapters 3 (Tensor Cores), 6 (roofline), 8 (Triton), 15 (layout, lowering).
**Blueprint coverage:** section 4 (Kaggle setup), section 7 (CUDA to Iris Xe table), phase 12.

All along, Iris Xe has done matmul with plain multiply-adds. NVIDIA GPUs have **Tensor Cores** that multiply a whole small block in one instruction. This chapter runs your chapter 8 Triton kernels on a real NVIDIA T4 and follows one `tl.dot` all the way down to that instruction. (This phase needs only phase 3, so you can do it any time after chapter 8.)

## Accessing a T4

Kaggle notebooks offer free GPU time (about 30 hours a week, sessions up to 12 hours; check the current offer). Create a notebook, set the accelerator to **GPU T4 x2**, turn on Internet (Kaggle asks you to verify a phone number before it allows GPUs), install your repo, and use only one of the two GPUs. Plan all T4 work into one or two sessions and stop idle ones.

## The fp16 versus fp32 experiment

The T4 (an older "Turing" GPU) only uses Tensor Cores for **fp16** matmul. An fp32 `tl.dot` runs on ordinary cores. So comparing the two is a clean Tensor Core test. Rough datasheet figures: ~8 TFLOPS fp32, ~65 TFLOPS fp16 on Tensor Cores, ~320 GB/s bandwidth. Measure your own.

Also compare with `torch.matmul`, which uses **cuBLAS** (NVIDIA's own expert-tuned library).

![On the T4, only fp16 matmul uses Tensor Cores](diagrams/20-fp16-vs-fp32.drawio.svg)

## Triton compilation stages

Like your compiler (chapters 14–15), Triton lowers step by step:

![How Triton compiles one tl.dot, stage by stage](diagrams/20-triton-stages.drawio.svg)

- **TTIR:** Triton's tile IR, very like your own.
- **TTGIR:** the same with **layouts** attached (chapter 15: which thread holds which element). This is where Triton decides to use Tensor Cores.
- **PTX:** NVIDIA's portable assembly. Here you'll find `mma` instructions: the Tensor Core multiply.

Dump every stage. The simplest way: a Triton launch returns the compiled kernel, and its `asm` dictionary holds each stage as text:

```python
compiled = matmul[grid](a, b, c, M, N, K, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32)   # your phase 3 kernel's arguments
print(compiled.asm.keys())            # ttir, ttgir, llir, ptx, ...
open("matmul.ptx", "w").write(compiled.asm["ptx"])
```

(`MLIR_ENABLE_DUMP=1` prints every stage too, at much greater length.) Then find the layout attributes in TTGIR and the `mma` lines in PTX, and annotate them in `docs/triton_walkthrough.md`.

## Mapping NVIDIA concepts to Iris Xe

| Idea | NVIDIA / Triton | Iris Xe / TileXe |
| --- | --- | --- |
| Unit of work | thread block / program | work-group |
| Lockstep lanes | warp (32) | sub-group (8, 16, 32) |
| Fast shared memory | shared memory | SLM |
| Matrix instruction | Tensor Core `mma` | none: register-blocked FMA, DP4A for int8 |
| Async copy to shared memory | `cp.async` | none: software prefetch |

## Fair cross-device comparison

A T4 is a 70-watt card with its own fast memory; Iris Xe is part of a 15-watt laptop chip. Raw speed between them says nothing about your kernels. Instead compare **roofline fractions**: how close each kernel gets to its own device's measured ceiling. "Matmul reached 60% of peak on Iris Xe and 75% on the T4" is a meaningful sentence.

## Build: phase 12

1. Run the phase 3 kernels in fp16 on the T4; check them against PyTorch on the GPU.
2. Time with `triton.testing.do_bench`; sweep block sizes with `@triton.autotune`.
3. Compare fp16 `tl.dot`, fp32 `tl.dot` and cuBLAS.
4. Dump the IR stages and write the walkthrough.
5. Measure the T4's own bandwidth and compute, and draw its roofline.
6. Save results, `pip list` and IR dumps.

**Done when (phase 12 gate):** fp16 `tl.dot` faster than fp32, and `mma` found in the PTX.
**Gate G7:** if `mma` is missing, check the inputs are fp16 and the shapes are big enough; if Kaggle has no T4, use Colab's.

## Review questions

- Why compare roofline **fractions** between Iris Xe and the T4, not raw speed?
- At which Triton stage does the choice to use Tensor Cores appear?
