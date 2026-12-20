# Chapter 6: Hardware characterization and the roofline model

*You need: chapters 2, 4 and 5. Blueprint: sections 2, 6 and 9, phase 2.*

A machine has two speed limits: how fast it computes and how fast it fetches. This chapter measures both and draws them on one chart that will judge every kernel you write.

## The two limits

1. **Peak compute**, the most FLOPs per second. A first guess for Iris Xe: 96 EUs × 16 FLOPs per clock × 1.3 GHz ≈ **2 TFLOPS** (2,000 GFLOPS) in fp32.
2. **Peak bandwidth**, the most bytes per second. About 26.5 GB/s on a similar laptop.

Both are guesses until you measure them.

## Work per byte

**Arithmetic intensity** is FLOPs done for every byte moved. It decides which limit a kernel hits.

- Vector add reads 8 bytes, writes 4, does 1 FLOP: about 0.08 FLOP/byte. Pure memory.
- GEMV with fp16 weights uses each 2-byte weight in one multiply-add (2 FLOPs): **1 FLOP/byte**. With 1-byte int8 weights: **2 FLOP/byte**.
- Matmul with M = 512 (reading a prompt) reuses each weight 512 times: hundreds of FLOPs per byte.

![Arithmetic intensity: FLOPs per byte moved decides which limit you hit](diagrams/06-intensity-scale.drawio.svg)

## The roofline

Plot speed (GFLOPS, upward) against arithmetic intensity (across), both on log scales, and the two limits form a roof.

![The roofline: how fast a kernel can possibly go](diagrams/06-roofline.drawio.svg)

- On the slanted part, a kernel is **memory-bound**: its speed is bandwidth × intensity.
- On the flat part, it's **compute-bound**: its speed is peak compute.
- The corner is the **ridge point**, peak ÷ bandwidth: 2,000 ÷ 26.5 ≈ 75 FLOP/byte.

Writing tokens (GEMV, 1–2 FLOP/byte) sits far left, so grade it in **GB/s**. Reading a prompt (matmul, M = 512) sits right, so grade it in **GFLOPS**. Every kernel becomes a dot on this chart, and the gap between dot and roof is what's left to win.

## Measuring honestly

One run proves nothing.

- **Warm up** first: early runs include compiling and loading.
- **Repeat** many times and report the **median**, the middle value when sorted, because one slow run can drag an average but not a median.
- Check the **CV** (coefficient of variation): how widely runs spread, as a share of the median. Above 5%, something disturbed the run.
- Save every raw timing as **JSON** (a simple text format for data): `name, device, shape, dtype, config, samples_ms[], median_ms, p95_ms, git_sha, timestamp`, where `git_sha` is the commit that produced it. Charts are drawn only from these files.

Chapter 21 goes deeper.

## Build: phase 2

1. **Bandwidth:** the four kernels of the classic **STREAM** benchmark: copy (`a[i] = b[i]`), scale (`a[i] = s × b[i]`), add (`a[i] = b[i] + c[i]`) and triad (`a[i] = b[i] + s × c[i]`), on buffers from 1 MB to 512 MB. Bytes read plus written, divided by time. Compare with NumPy on the CPU.
2. **Peak compute:** long chains of multiply-adds with almost no memory reads, in fp32, fp16 and int32. Keep several separate running totals per work-item: each multiply-add waits for the previous one on the same total, so one total leaves the chip idle. Add an int8 loop with `dot_acc_sat` (OpenCL's name for DP4A) if `clinfo` listed `cl_khr_integer_dot_product`.
3. **Launch overhead:** the fixed cost of starting any kernel. Time 1,000 empty ones. One generated token needs about 480 launches, so this adds up.
4. **SLM bandwidth:** a kernel that only reads and writes `__local`.
5. **Sustained run:** a 15-watt chip heats up and slows down. Run for 5 minutes while `intel_gpu_top` logs clock and temperature, and choose your warm-up length and power settings from what you see.
6. Write `bench/roofline.py` to draw the chart from your measured limits.

**Done when (phase 2 gate):** limits recorded for fp32, fp16 and int8.
**Gate G2:** CV under 5%. If not, fix the noise before measuring anything else.

![Phase 2: measure the machine, then draw its roofline](diagrams/06-phase2-measure.drawio.svg)

## Before you go on

- Why is writing tokens memory-bound but reading a long prompt compute-bound?
- What does it mean when a kernel's dot sits far below the slanted part of the roof?
