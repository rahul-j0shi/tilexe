# Chapter 19: Autotuning

*You need: chapters 6, 8, 15 and 18. Blueprint: section 7, phase 11.*

**This phase is optional.** Do it once the engine chats and the compiler can generate the kernels you want to tune. Until then the defaults are fine, and you can skip to chapter 20.

The compiler's passes make many choices: tile sizes, work-group shape, sub-group size, unroll factor, whether to use SLM, vector width. The best choice changes with the matrix shape. Rather than guess, **try them and time them**. That's **autotuning**.

## A configuration

One set of choices is a **config**:

```text
Config(BM, BN, BK, wg_shape, sg_size, unroll, use_slm, vec_width)
```

## The search

1. **List** the options: powers of two within the device's limits, and only the sub-group sizes `clinfo` reported.
2. **Prune** the impossible: configs needing more SLM than exists, exceeding the maximum work-group size, or not dividing the tile evenly. This often removes most of the list for free.
3. **Time** each survivor: 3 warm-up runs, then at least 10 timed runs with profiling events; keep the median. That's lighter than chapter 21's full protocol, because tuning tries many configs; benchmark the winner with the full protocol afterwards. Start from a sensible default and try random configs until a time budget runs out. Use a full grid only for matmul, to draw a heatmap.
4. **Cache** the winner in a JSON file keyed by kernel, shape, dtypes, device and driver version, so the search never repeats.

![Autotuning: try configs, time them, keep the winner](diagrams/19-autotune-loop.drawio.svg)

## Seeing the landscape

Pick the two settings that matter most (say BM and BN) and colour each square by GFLOPS:

![A heatmap of BM × BN (illustration: darker = faster)](diagrams/19-heatmap.drawio.svg)

You'll see the best spot, and that its neighbours are often nearly as good.

## Was it worth it

Report the tuning time, the default speed, the tuned speed and the winning config. If ten minutes of tuning bought 2%, say so.

## Build: phase 11

The search space, pruning, timing loop, JSON cache and the matmul heatmap.

**Done when (phase 11 gate):** tuned beats default on at least 3 shapes. Then rerun the phase 10 benchmarks with the tuned configs.

## Before you go on

- Why must the cache key include the driver version?
- Why prune before timing instead of timing everything?
