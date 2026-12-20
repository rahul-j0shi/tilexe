# Chapter 21: Benchmark methodology

*You need: chapters 6 and 20. Blueprint: section 9; used from phase 2 on.*

A laptop is a noisy place to measure. It heats up, slows down, and runs other things behind your back. This chapter is how to get numbers you can trust, and defend.

## The protocol

1. **Same state every time:** plugged in, performance power profile, nothing else running. Write down the settings and versions.
2. **Cool down** between runs, and log temperature and GPU clock during every run.
3. **Warm up:** at least 10 untimed runs per kernel config and one untimed generation per model config. Compiling and first loading are reported separately, as **cold start**.
4. **Repeat:** kernels at least 30 timed runs, in 3 separate program launches; models 5 generations of 128 tokens.
5. **Pin the CPU:** the i7-1355U has 2 fast performance cores and 8 slower efficiency cores, and the slow ones add noise. `taskset -c 0-3 python bench.py` keeps the program on the first four logical CPUs, which belong to the fast cores (check with `lscpu --extended`).
6. **Interleave** variants as A, B, B, A, so heating affects both equally, and shuffle the order of shapes.
7. **Time correctly:** device events for kernels; a wall clock around the whole call for end-to-end runs.
8. **Correct first:** record a result only if the kernel passed its check on the same inputs.
9. **Keep raw files:** every sample is saved as JSON, and charts are drawn only from them.

![The benchmark protocol, in order](diagrams/21-protocol.drawio.svg)

![Why interleave A, B, B, A: the chip heats up and slows over time](diagrams/21-abba.drawio.svg)

## Reading the numbers

- Report the **median**, the **5th and 95th percentiles**, and the count, never just an average. The 5th percentile is the time only 5% of runs beat; the 95th is the time only 5% were slower than.

![20 timings of one kernel, sorted: report the median and the 5th and 95th percentiles](diagrams/21-median-percentiles.drawio.svg)

- **CV** above 5% means something disturbed the run. Rerun.
- A speedup claim needs a **confidence interval**, a range the true speedup very likely lies in, computed by **bootstrap**: resampling your own measurements many times. If the interval includes 1.0×, the honest verdict is "no difference".
- Keep outliers in the raw files. Remove them from summaries only by a written rule, and say how many.

## What gets reported

For kernels: time, GFLOPS, GB/s, roofline fraction and arithmetic intensity. For the model: **TTFT** (time to first token: how long until the reply starts), prefill and decode tokens per second, time between tokens (median and 95th percentile), peak memory, launches per token, and compile time.

## What to compare against

- **The engine on its `torch` backend:** the same model, weights and sampling as your GPU runs, with PyTorch on the CPU doing the maths. The gap to `opencl` and `tilexe` is exactly what your kernels are worth.
- **llama.cpp:** a widely used, well-tuned engine, run on the same laptop with the same prompts, in its CPU build and its Vulkan build (Vulkan is another way to program GPUs). Its Q8_0 format groups weights in 32s; TileXe uses 128. **Say so next to every comparison.**
- **Hugging Face transformers on the CPU:** the simple reference.

The goal isn't to win. It's to explain every gap with the roofline.

## Traps

| Trap | Defence |
| --- | --- |
| heat slows the chip | log clocks, cool down, discard throttled runs |
| something running in the background | check before each run; rerun if CV > 5% |
| CPU and GPU sharing bandwidth | never benchmark both at once (except the hybrid test) |
| compile and cache effects | separate cold start from steady state |
| a baseline quantized differently | state it beside the number; compare error too |
| showing only the good results | keep every raw file; list every config run, losers included |

## Before you go on

- Why the median and not the mean?
- Why interleave A, B, B, A instead of all A then all B?
