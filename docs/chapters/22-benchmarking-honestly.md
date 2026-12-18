# Chapter 22: Benchmarking honestly

**You need:** chapter 6 (first taste of measuring), chapter 21 (correct before fast).
**Serves blueprint:** section 9 (benchmark methodology), phase 13; used from phase 2 on.

A laptop is a noisy place to measure: it heats up, slows down, and runs other things. This chapter is how to get numbers you can trust and defend.

## The protocol, in plain steps

1. **Same machine state:** plugged in, performance power profile, nothing else running. Write down the settings and versions.
2. **Cool down** between runs; log temperature and GPU clock during every run.
3. **Warm up:** at least 10 untimed runs per kernel config, one untimed generation per model config. Compile time and first-load time are reported separately as **cold start**.
4. **Repeat:** kernels at least 30 timed runs, in 3 separate program launches; models 5 generations of 128 tokens.
5. **Pin the CPU** to fixed cores (`taskset`) so its efficiency cores don't add noise.
6. **Interleave** variants as A, B, B, A so heat drift affects both equally; shuffle shape order.
7. **Time correctly:** device events for kernels; wall clock around the whole call for end to end.
8. **Correct first:** a result is only recorded if the kernel passed its check on the same inputs.
9. **Raw files:** every sample saved as JSON; charts are made only from these.

![The benchmark protocol, in order](diagrams/22-protocol.drawio.svg)

![Why interleave A, B, B, A: the chip heats up and slows over time](diagrams/22-abba.drawio.svg)

## Statistics, simply

- Report **median**, 5th and 95th percentile, and the count. Never just an average.
- **CV** over 5%? Something disturbed the run. Rerun.
- A speedup claim needs a **confidence interval** (computed by resampling your samples many times, called **bootstrap**). If the interval includes 1.0×, you say "no difference".
- Keep outliers in the raw files. Remove them from summaries only by a written rule, and say how many.

## Metrics you'll report

Kernel time, GFLOPS, GB/s, roofline fraction, arithmetic intensity, and for the model: **TTFT** (time to first token), prefill tokens/s, decode tokens/s, time between tokens (median and p95), peak memory, launches per token, compile time.

## Baselines: what to compare against

- **PyTorch on the CPU:** the simple reference.
- **llama.cpp:** a widely used, well-tuned engine, run on the same laptop with the same prompts, in its CPU and Vulkan builds. Its Q8_0 format uses groups of 32 weights; TileXe uses 128. **Say this next to every comparison.**
- **Hugging Face transformers on the CPU:** the naive reference.
- On the T4: **cuBLAS** via `torch.matmul`.

The goal isn't to win. It's to explain every gap with the roofline.

## Things that can fool you

| Trap | Defence |
| --- | --- |
| Heat slows the chip | log clocks; cool down; discard throttled runs |
| Something running in the background | check before each run; rerun if CV > 5% |
| CPU and GPU sharing memory bandwidth | never benchmark both at once (except the hybrid test) |
| Compile and cache effects | separate cold start from steady state |
| Different quantization in a baseline | state it beside the number; compare error too |
| Only showing the good results | keep every raw file; list every config run, including losers |

## Check yourself

- Why the median and not the mean?
- Why interleave A, B, B, A instead of running all A then all B?
