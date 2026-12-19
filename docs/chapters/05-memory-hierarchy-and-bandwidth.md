# Chapter 5: The memory hierarchy and bandwidth

**Prerequisites:** chapters 2–4.
**Blueprint coverage:** section 2 (decode ceiling), section 13 (coalescing, bank conflict, register pressure); concepts for phases 2, 4, 5.

You now know how to run a kernel. The surprise of GPU work: the maths is usually cheap. **Fetching the numbers** is what's slow.

## The memory hierarchy

Think of a desk in a library.

| Place | OpenCL name | Size | Speed | Picture |
| --- | --- | --- | --- | --- |
| Global memory | `__global` | GBs (the system RAM) | slowest | the library shelves |
| Shared local memory (SLM) | `__local` | ~64 KB per work-group | fast | a shared table for your team |
| Registers | private variables | a few hundred bytes per work-item | fastest | what's in your hands |

Rule: fetch from the shelves **once**, keep it on the table or in your hands, and use it **many times**. Almost every optimisation in this project is a version of that rule.

![Where a number can live: smaller is faster](diagrams/05-memory-places.drawio.svg)

## Memory bandwidth

**Bandwidth** is how many bytes per second memory can deliver, in **GB/s**. A similar laptop measured about 26.5 GB/s. Chapter 6 measures the real figure on the machine in front of you. It depends on whether your RAM runs in **dual-channel** mode: with two memory sticks (or soldered memory wired as two channels), the chip can read from both at once, roughly doubling bandwidth. `sudo dmidecode -t memory` shows it.

## The decode speed limit

To generate one word, the model multiplies one vector by every weight matrix (a GEMV, chapter 2). So it must read **every weight once**, and each weight is used in just one multiply-add. The maths is tiny; the reading is the cost. So:

```text
words per second ≤ bandwidth ÷ bytes of weights
```

Qwen3-0.6B in fp16 is ~1.2 GB. At 26.5 GB/s: at most ~22 words/s. In int8 (~0.6 GB): ~44/s. In int4 (~0.35 GB): ~75/s.

No clever kernel beats this ceiling. It's why the project keeps saying generation is **bandwidth-bound**, and why smaller number formats (chapter 9) matter so much.

![Words per second ≤ bandwidth ÷ bytes of weights (Qwen3-0.6B, 26.5 GB/s)](diagrams/05-decode-ceiling.drawio.svg)

## Common bandwidth losses

**1. Uncoalesced reads.** Memory delivers data in chunks. If work-item 0 reads slot 0, item 1 reads slot 1, and so on, one chunk serves many work-items. That's **coalescing**. If they read slots far apart, each needs its own chunk, and most of each chunk is thrown away.

![Coalesced reads share one memory chunk; scattered reads need many](diagrams/05-coalescing.drawio.svg)

**2. Bank conflicts.** SLM is split into **banks**, like checkout lanes. If several work-items hit the same bank at once, they queue. Fix: pad your arrays slightly so they spread out.

**3. Register pressure.** If each work-item keeps too many values in its hands, the GPU can run fewer work-items at once, or spills values back to slow memory.

## Memory shared between CPU and GPU

The CPU and GPU share RAM and its bandwidth. So "run half on the CPU and half on the GPU" doesn't double your speed the way it would with a separate graphics card. Chapter 18 tests exactly this.

## Review questions

- Why does the model generate words faster in int8 than in fp16, even with the same kernel design?
- What does "fetch once, use many times" mean in terms of the three memory places?
