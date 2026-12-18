# Chapter 19: The engine, fusion and scheduling

**You need:** chapters 11 (sampling, prefill, decode), 13 (fusion plan), 16 (tuned configs), 18 (a correct forward pass).
**Serves blueprint:** section 3 (Python host), section 8 (engine interface, generation), phase 11.

Chapter 18 gave you a forward pass that's correct. The **engine** wraps it into something you can chat with, then makes it faster by cutting waste around the kernels.

## The generation loop

![The generation loop](diagrams/19-generation-loop.drawio.svg)

Sampling options: greedy (tests), and temperature, top-k, top-p (chat). Stream each token to the screen as it's chosen.

## Where time is lost outside the kernels

At decode, each token needs hundreds of tiny kernel launches. Python and the driver add a little time to each. Four fixes:

1. **Fuse the graph** (chapter 13's table): join Q, K and V into one matmul, gate and up into one, and fold SiLU, multiply and residual adds into the matmul's final step. Count launches per token before and after; report the **time saved**, not only the count.
2. **Pre-bind kernel arguments** so each launch does less work.
3. **Reuse buffers** instead of allocating new ones.
4. **Don't wait after each kernel.** Queue them all, and wait once per token (`finish`).

![Don't wait after each kernel: queue them, wait once per token](diagrams/19-host-overhead.drawio.svg)

## The hybrid test

Idea: prefill on the GPU (it's good at that), decode on the CPU. But on your laptop they share memory bandwidth (chapter 5), so the gain may be small. Measure it and report it either way. A clear "it didn't help, and here's why" is a real result.

![The hybrid test: GPU prefill, CPU decode, one shared memory](diagrams/19-hybrid-test.drawio.svg)

## The finished interface

```bash
python -m tilexe.engine.chat --model Qwen/Qwen3-1.7B --dtype int8
```

and in Python, `engine.generate(messages, ...)`, which also reports stats: time to first token, prefill and decode tokens/s, peak memory, launches per token.

## Build: phase 11

Generation loop and sampling, graph fusion with launch counts, host-overhead fixes, the hybrid test, and the chat CLI.

**Done when (phase 11 gate):** 1.7B int8 chats coherently, and launches per token are reduced.

## Check yourself

- Why does waiting after every kernel slow decode down so much?
- What would you expect from the hybrid test on a laptop with shared RAM, and why?
