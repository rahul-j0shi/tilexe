# Chapter 18: The inference engine and runtime scheduling

**Prerequisites:** chapters 11 (sampling, prefill, decode), 13 (fusion plan), 17 (a correct forward pass).
**Blueprint coverage:** section 3 (Python host), section 8 (engine interface, generation), phase 10.

Chapter 17 gave you a forward pass that's correct. The **engine** wraps it into something you can chat with, then makes it faster by cutting waste around the kernels.

## The generation loop

![The generation loop](diagrams/18-generation-loop.drawio.svg)

Sampling options: greedy (tests), and temperature, top-k, top-p (chat). Stream each token to the screen as it's chosen.

## Host overhead

At decode, each token needs hundreds of tiny kernel launches. Python and the driver add a little time to each. Four fixes:

1. **Fuse the graph** using chapter 13's fusion plan: write the fused kernels by hand and add them to the ops interface as fused operations (the `torch` backend just does the unfused steps in a row). Count launches per token before and after, and report the **time saved**, not only the count.
2. **Pre-bind kernel arguments:** set each kernel's buffers once with `set_args`, instead of passing them again on every launch.
3. **Reuse buffers** instead of allocating new ones.
4. **Don't wait after each kernel.** Queue them all, and wait once per token with `queue.finish()`, which waits for everything queued so far.

![Don't wait after each kernel: queue them, wait once per token](diagrams/18-host-overhead.drawio.svg)

## Hybrid CPU-GPU experiment

Idea: prefill on the GPU (it's good at that), decode on the CPU. But on an Iris Xe laptop they share memory bandwidth (chapter 5), so the gain may be small. Measure it and report it either way. A clear "it didn't help, and here's why" is a real result.

![The hybrid test: GPU prefill, CPU decode, one shared memory](diagrams/18-hybrid-test.drawio.svg)

## Engine interface

```bash
python -m tilexe.engine.chat --model Qwen/Qwen3-0.6B --dtype int8 --kernels opencl
tilexe chat          # the same, through the tilexe command
```

and in Python, `engine.generate(messages, ...)`, which also reports stats: time to first token, prefill and decode tokens/s, peak memory, launches per token.

## Build: phase 10

Generation loop and sampling, graph fusion with launch counts, host-overhead fixes, the hybrid test, and the chat CLI.

The engine runs on the `opencl` backend, your hand-written kernels. Your compiler's kernels join it in chapter 22 (phase 12), whether or not the compiler is finished yet. Every kernel runs on a sensible default configuration (tile sizes and so on). Chapter 19's optional autotuner can tune them later.

**Done when (phase 10 gate):** 0.6B int8 chats coherently on `opencl`, and launches per token are reduced.

## Review questions

- Why does waiting after every kernel slow decode down so much?
- What would you expect from the hybrid test on a laptop with shared RAM, and why?
