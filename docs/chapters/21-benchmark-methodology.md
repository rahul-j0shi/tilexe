# Chapter 21: Benchmark methodology

**Prerequisites:** chapter 6 (first taste of measuring), chapter 20 (correct before fast).
**Blueprint coverage:** section 9 (benchmark methodology), phase 12; used from phase 2 on.

A laptop is a noisy place to measure: it heats up, slows down, and runs other things. This chapter is how to get numbers you can trust and defend.

## Measurement protocol

1. **Same machine state:** plugged in, performance power profile, nothing else running. Write down the settings and versions.
2. **Cool down** between runs; log temperature and GPU clock during every run.
3. **Warm up:** at least 10 untimed runs per kernel config, one untimed generation per model config. Compile time and first-load time are reported separately as **cold start**.
4. **Repeat:** kernels at least 30 timed runs, in 3 separate program launches; models 5 generations of 128 tokens.
5. **Pin the CPU** to fixed cores so its slower efficiency cores don't add noise. The reference laptop's i7-1355U has 2 fast performance cores and 8 efficiency cores (other laptops differ); `taskset -c 0-3 python bench.py` keeps the Python host on the first four logical CPUs, which belong to the performance cores (check with `lscpu --extended`).
6. **Interleave** variants as A, B, B, A so heat drift affects both equally; shuffle shape order.
7. **Time correctly:** device events for kernels; wall clock around the whole call for end to end.
8. **Correct first:** a result is only recorded if the kernel passed its check on the same inputs.
9. **Raw files:** every sample saved as JSON; charts are made only from these.

![The benchmark protocol, in order](diagrams/21-protocol.drawio.svg)

![Why interleave A, B, B, A: the chip heats up and slows over time](diagrams/21-abba.drawio.svg)

## Statistics

- Report **median**, 5th and 95th percentile, and the count. Never just an average. The 5th percentile is the value that 5% of runs were faster than; the 95th, the value only 5% were slower than.

![20 timings of one kernel, sorted: report the median and the 5th and 95th percentiles](diagrams/21-median-percentiles.drawio.svg)

- **CV** over 5%? Something disturbed the run. Rerun.
- A speedup claim needs a **confidence interval** (computed by resampling your samples many times, called **bootstrap**). If the interval includes 1.0×, you say "no difference".
- Keep outliers in the raw files. Remove them from summaries only by a written rule, and say how many.

## Reported metrics

Kernel time, GFLOPS, GB/s, roofline fraction, arithmetic intensity, and for the model: **TTFT** (time to first token), prefill tokens/s, decode tokens/s, time between tokens (median and p95), peak memory, launches per token, compile time.

## Baselines

- **The engine on its `torch` backend:** the same model, weights and sampler as your GPU runs, with PyTorch on the CPU doing the maths. The gap to `opencl` and `tilexe` is exactly what your kernels are worth (chapter 17).
- **llama.cpp:** a widely used, well-tuned engine, run on the same laptop with the same prompts, in its CPU build and its Vulkan build (Vulkan is another way to program GPUs, which llama.cpp uses on Intel). Its Q8_0 format uses groups of 32 weights; TileXe uses 128. **Say this next to every comparison.**
- **Hugging Face transformers on the CPU:** the naive reference.

The goal isn't to win. It's to explain every gap with the roofline.

## Sources of error

| Trap | Defence |
| --- | --- |
| Heat slows the chip | log clocks; cool down; discard throttled runs |
| Something running in the background | check before each run; rerun if CV > 5% |
| CPU and GPU sharing memory bandwidth | never benchmark both at once (except the hybrid test) |
| Compile and cache effects | separate cold start from steady state |
| Different quantization in a baseline | state it beside the number; compare error too |
| Only showing the good results | keep every raw file; list every config run, including losers |

## Review questions

- Why the median and not the mean?
- Why interleave A, B, B, A instead of running all A then all B?
