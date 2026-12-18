# Chapter 6: Measuring the hardware and the roofline

**You need:** chapters 2 (FLOPs), 4 (profiling), 5 (bandwidth).
**Serves blueprint:** section 2 (peaks), section 6 (what bounds each regime), section 9 (definitions), phase 2.

Chapter 5 said memory usually limits you, and chapter 2 counted FLOPs. Now you measure your machine's two limits and put them on one chart.

## Two ceilings

1. **Peak compute:** the most FLOPs per second the GPU can do. Guess for Iris Xe: 96 EUs × 16 FLOPs per clock × 1.3 GHz ≈ **2 TFLOPS** (2,000 GFLOPS) in fp32. Treat it as a guess until you measure.
2. **Peak bandwidth:** the most bytes per second memory delivers. Unknown until measured; ~26.5 GB/s on a similar laptop.

## Arithmetic intensity: work per byte

**Arithmetic intensity** = FLOPs done ÷ bytes moved.

- Vector add: read 8 bytes, write 4, do 1 FLOP → ~0.08 FLOP/byte. Hopeless; pure memory.
- GEMV with fp16 weights: each 2-byte weight is used in one multiply-add (2 FLOPs) → **1 FLOP/byte**. With int8 weights (1 byte) → **2 FLOP/byte**.
- Matmul with M = 512 (prompt processing): each weight is reused 512 times → hundreds of FLOPs per byte.

## The roofline: one chart that explains everything

Plot achievable GFLOPS (up) against arithmetic intensity (across), both on log scales.

![The roofline: how fast a kernel can possibly go](diagrams/06-roofline.drawio.svg)

- Left of the **ridge point**, you're **memory-bound**: speed = bandwidth × intensity.
- Right of it, you're **compute-bound**: speed = peak compute.
- Ridge point = peak ÷ bandwidth. With the guesses above: 2,000 ÷ 26.5 ≈ 75 FLOP/byte.

Generating words (GEMV, ~1–2 FLOP/byte) is far left: bandwidth-bound, so grade it in **GB/s**. Reading the prompt (matmul, M = 512) is right: compute-bound, so grade it in **GFLOPS**. Every kernel you write gets a dot on this chart, and its distance below the roof tells you how much is left to gain.

## Other things worth measuring

- **Launch overhead:** the fixed cost of starting any kernel. Time 1,000 empty ones. One generated word needs ~480 launches, so this adds up.
- **SLM bandwidth:** how fast the shared table is.
- **Sustained behaviour:** a 15-watt laptop chip heats up and slows down. Run 5 minutes and log clock and temperature.

## Measuring honestly (a first taste)

One run proves nothing. For every measurement:

- Warm up first (the first runs include compiling and loading).
- Repeat many times; report the **median**, not the average (one slow outlier wrecks an average).
- Check the **coefficient of variation** (CV: spread ÷ median). Above 5% means something is disturbing the run.
- Save raw samples as JSON: `name, device, shape, dtype, config, samples_ms[], median_ms, p95_ms, git_sha, timestamp`. Plots are made only from these files.

Chapter 22 goes deeper.

## Build: phase 2

1. **Bandwidth:** STREAM-style kernels (copy, scale, add, triad) on buffers from 1 MB to 512 MB. Compare with NumPy copies on the CPU.
2. **Peak compute:** kernels that do long chains of multiply-adds with many independent running totals (so they don't wait on each other), for fp32, fp16 and int32, plus an int8 dot-product loop with `dot_acc_sat` if the extension is present.
3. **Launch overhead:** 1,000 empty kernels.
4. **SLM bandwidth:** a kernel that only reads and writes `__local`.
5. **Sustained run:** 5 minutes with `intel_gpu_top`; decide your warm-up length and power settings from it.
6. Write `bench/roofline.py` that draws the chart from your measured ceilings.

**Done when (phase 2 gate):** ceilings recorded for fp32, fp16 and int8.
**Gate G2:** CV under 5%. If not, fix the noise before measuring anything else.

![Phase 2: measure the machine, then draw its roofline](diagrams/06-phase2-measure.drawio.svg)

## Check yourself

- Why is generating text memory-bound but reading a long prompt compute-bound?
- What does it mean if a kernel's dot sits far below the slanted part of the roof?
