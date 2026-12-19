# Chapter 19: Autotuning

**Prerequisites:** chapters 6 (measuring), 8 (`@triton.autotune`), 15 (passes and their choices), 18 (a working engine).
**Blueprint coverage:** section 7 (autotuner), phase 11.

**This phase is optional.** Do it once the engine chats; until then the defaults are fine. You can skip straight to chapter 20.

Chapter 15's passes make many choices: tile sizes, work-group shape, sub-group size, unroll factor, whether to use SLM, vector width. The best choice changes with the matrix shape. Rather than guess, **try them and time them**. That's autotuning.

## Tuning configuration

One set of choices is a **config**:

```text
Config(BM, BN, BK, wg_shape, sg_size, unroll, use_slm, vec_width)
```

## Tuning procedure

1. **Search space:** list the options. Powers of two within device limits; sub-group sizes only from what `clinfo` reported.
2. **Prune:** throw out configs that can't work: need more SLM than the device has, exceed the max work-group size, or don't divide the tile evenly. This often removes most of the list for free.
3. **Time:** for each remaining config, 3 warm-up runs, then at least 10 timed runs with profiling events; keep the median. This is lighter than chapter 21's full protocol because tuning tries many configs; benchmark the winner with the full protocol. Start from a sensible default, then try random configs until a time budget runs out. Do a full grid only for matmul, to draw a heatmap.
4. **Cache:** save the winner in a JSON file keyed by kernel, shape, dtypes, device and driver version. Next time, no tuning needed.

![Autotuning: try configs, time them, keep the winner](diagrams/19-autotune-loop.drawio.svg)

## Tuning heatmap

Pick the two settings that matter most (say BM and BN), and colour each square by GFLOPS:

![A heatmap of BM × BN (illustration: darker = faster)](diagrams/19-heatmap.drawio.svg)

You'll see the best spot, and that its neighbours are often nearly as good.

## Reporting tuning cost

Report: tuning time, default speed, tuned speed, and the winning config. If tuning takes ten minutes to gain 2%, say so.

## Build: phase 11

Search space, pruning, timing loop, JSON cache, and the matmul heatmap.

**Done when (phase 11 gate):** tuned beats default on at least 3 shapes. Then rerun the phase 10 benchmarks with the tuned configs.

## Review questions

- Why must the cache key include the driver version?
- Why prune before timing instead of just timing everything?
