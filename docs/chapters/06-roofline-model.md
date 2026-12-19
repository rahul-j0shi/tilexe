# Chapter 6: Hardware characterization and the roofline model

**Prerequisites:** chapters 2 (FLOPs), 4 (profiling), 5 (bandwidth).
**Blueprint coverage:** section 2 (peaks), section 6 (what bounds each regime), section 9 (definitions), phase 2.

Chapter 5 said memory usually limits you, and chapter 2 counted FLOPs. Now you measure your machine's two limits and put them on one chart.

## Peak compute and peak bandwidth

1. **Peak compute:** the most FLOPs per second the GPU can do. Guess for Iris Xe: 96 EUs × 16 FLOPs per clock × 1.3 GHz ≈ **2 TFLOPS** (2,000 GFLOPS) in fp32. Treat it as a guess until you measure.
2. **Peak bandwidth:** the most bytes per second memory delivers. Unknown until measured; ~26.5 GB/s on a similar laptop.

## Arithmetic intensity

**Arithmetic intensity** = FLOPs done ÷ bytes moved.

- Vector add: read 8 bytes, write 4, do 1 FLOP → ~0.08 FLOP/byte. Hopeless; pure memory.
- GEMV with fp16 weights: each 2-byte weight is used in one multiply-add (2 FLOPs) → **1 FLOP/byte**. With int8 weights (1 byte) → **2 FLOP/byte**.
- Matmul with M = 512 (prompt processing): each weight is reused 512 times → hundreds of FLOPs per byte.

![Arithmetic intensity: FLOPs per byte moved decides which limit you hit](diagrams/06-intensity-scale.drawio.svg)

## The roofline model

Plot achievable GFLOPS (up) against arithmetic intensity (across), both on log scales.

![The roofline: how fast a kernel can possibly go](diagrams/06-roofline.drawio.svg)

- Left of the **ridge point**, you're **memory-bound**: speed = bandwidth × intensity.
- Right of it, you're **compute-bound**: speed = peak compute.
- Ridge point = peak ÷ bandwidth. With the guesses above: 2,000 ÷ 26.5 ≈ 75 FLOP/byte.

Generating words (GEMV, ~1–2 FLOP/byte) is far left: bandwidth-bound, so grade it in **GB/s**. Reading the prompt (matmul, M = 512) is right: compute-bound, so grade it in **GFLOPS**. Every kernel you write gets a dot on this chart, and its distance below the roof tells you how much is left to gain.

## Measurement basics

One run proves nothing. For every measurement:

- Warm up first (the first runs include compiling and loading).
- Repeat many times; report the **median**, not the average (one slow outlier wrecks an average).
- Check the **coefficient of variation** (CV: spread ÷ median). Above 5% means something is disturbing the run.
- Save raw samples as JSON: `name, device, shape, dtype, config, samples_ms[], median_ms, p95_ms, git_sha, timestamp`. Plots are made only from these files.

Chapter 22 goes deeper.

## Build: phase 2

1. **Bandwidth:** four tiny kernels from the classic STREAM benchmark: copy (`a[i] = b[i]`), scale (`a[i] = s × b[i]`), add (`a[i] = b[i] + c[i]`) and triad (`a[i] = b[i] + s × c[i]`). Run them on buffers from 1 MB to 512 MB, count bytes read plus written, and divide by the time. Compare with NumPy copies on the CPU.
2. **Peak compute:** kernels that do long chains of multiply-adds and almost no memory reads, for fp32, fp16 and int32. Keep several separate running totals per work-item: each multiply-add must wait for the one before it on the same total, so with only one total the chip sits idle between steps. Add an int8 loop using `dot_acc_sat`, OpenCL's name for DP4A, if `clinfo` listed `cl_khr_integer_dot_product`.
3. **Launch overhead:** the fixed cost of starting any kernel. Time 1,000 empty ones. One generated token needs ~480 launches, so this adds up.
4. **SLM bandwidth:** how fast the shared table is. Use a kernel that only reads and writes `__local`.
5. **Sustained run:** a 15-watt laptop chip heats up and slows down. Run for 5 minutes with `intel_gpu_top` (installed in phase 1; it shows the GPU's clock speed live) logging clock and temperature, and decide your warm-up length and power settings from it.
6. Write `bench/roofline.py` that draws the chart from your measured ceilings.

**Done when (phase 2 gate):** ceilings recorded for fp32, fp16 and int8.
**Gate G2:** CV under 5%. If not, fix the noise before measuring anything else.

![Phase 2: measure the machine, then draw its roofline](diagrams/06-phase2-measure.drawio.svg)

## Review questions

- Why is generating text memory-bound but reading a long prompt compute-bound?
- What does it mean if a kernel's dot sits far below the slanted part of the roof?
