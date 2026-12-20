# Chapter 18: The inference engine and runtime scheduling

*You need: chapters 11, 13 and 17. Blueprint: sections 3 and 8, phase 10.*

Chapter 17 gave you a forward pass that's correct. The **engine** turns it into something you can talk to, then makes it quicker by cutting the waste around the kernels.

## The generation loop

![The generation loop](diagrams/18-generation-loop.drawio.svg)

Use greedy sampling for tests, and temperature, top-k and top-p for chat. Print each token the moment it's chosen.

## The cost around the kernels

Every decoded token needs hundreds of tiny kernel launches, and Python and the driver add a little time to each. Four fixes:

1. **Fuse.** Hand-write chapter 13's fused kernels and add them to the ops interface as fused operations (the `torch` backend simply runs the unfused steps in a row). Count launches per token before and after, and report the **time saved**, not just the count.
2. **Bind arguments once.** Give each kernel its buffers once with `set_args`, instead of on every launch.
3. **Reuse buffers** instead of allocating new ones.
4. **Don't wait after each kernel.** Queue them all and wait once per token with `queue.finish()`, which waits for everything queued so far.

![Don't wait after each kernel: queue them, wait once per token](diagrams/18-host-overhead.drawio.svg)

## The hybrid experiment

The idea: read the prompt on the GPU, where it shines, and write the reply on the CPU. But on this laptop the two share memory bandwidth (chapter 5), so the gain may be small. Measure it and report it either way; a clear "it didn't help, and here's why" is a real result.

![The hybrid test: GPU prefill, CPU decode, one shared memory](diagrams/18-hybrid-test.drawio.svg)

## Using it

```bash
python -m tilexe.engine.chat --model Qwen/Qwen3-0.6B --dtype int8 --kernels opencl
tilexe chat          # the same, through the tilexe command
```

In Python, `engine.generate(messages, ...)` streams the reply and reports its stats: time to first token, prefill and decode tokens per second, peak memory, launches per token.

## Build: phase 10

The generation loop and sampling, fused kernels with launch counts, the four host fixes, the hybrid test, and the chat command.

The engine runs on `opencl`, your hand-written kernels. The compiler's kernels join it in chapter 22 (phase 12), finished or not. Every kernel uses a sensible default configuration (tile sizes and so on); chapter 19's optional autotuner can improve them later.

**Done when (phase 10 gate):** 0.6B int8 chats coherently on `opencl`, and launches per token have dropped.

## Before you go on

- Why does waiting after every kernel slow decode down so much?
- What do you expect from the hybrid test on a laptop with shared memory, and why?
