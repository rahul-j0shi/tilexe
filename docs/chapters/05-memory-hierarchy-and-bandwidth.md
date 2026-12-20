# Chapter 5: The memory hierarchy and bandwidth

*You need: chapters 2–4. Blueprint: sections 2 and 13; ideas for phases 2, 4 and 5.*

Here is the surprise at the heart of GPU work: the maths is cheap. **Fetching the numbers** is what's slow.

## Where a number can live

Picture a desk in a library.

| Place | OpenCL name | Size | Speed | In the library |
| --- | --- | --- | --- | --- |
| Global memory | `__global` | gigabytes (the system RAM) | slowest | the shelves |
| Shared local memory (**SLM**) | `__local` | about 64 KB per work-group | fast | a table your team shares |
| **Registers** | ordinary variables | a few hundred bytes per work-item | fastest | what's in your hands |

![Where a number can live: smaller is faster](diagrams/05-memory-places.drawio.svg)

The rule: **fetch from the shelves once, keep it close, use it many times.** Nearly every optimisation in this project is that rule in a new outfit.

## Bandwidth

**Bandwidth** is how many bytes per second memory can deliver, measured in **GB/s**. A laptop like the reference one measured about 26.5 GB/s; chapter 6 measures yours. It depends on **dual-channel** memory: two memory channels can be read at once, roughly doubling bandwidth. `sudo dmidecode -t memory` shows whether you have it.

## The speed limit on writing words

To produce one new **token** (a word or piece of a word; chapter 11), the model multiplies one vector by every weight matrix. Every weight is read once and used in a single multiply-add. The maths is tiny; the reading is the cost. So:

```text
tokens per second ≤ bandwidth ÷ bytes of weights
```

Qwen3-0.6B in fp16 is about 1.2 GB. At 26.5 GB/s that's at most about 22 tokens per second. In int8 (0.6 GB), about 44. In int4, half a byte per weight (0.35 GB), about 75.

![Words per second ≤ bandwidth ÷ bytes of weights (Qwen3-0.6B, 26.5 GB/s)](diagrams/05-decode-ceiling.drawio.svg)

No clever kernel beats this ceiling. Generating text is **bandwidth-bound**, and that is why smaller number formats (chapter 9) matter so much.

## Three ways to waste bandwidth

**Scattered reads.** Memory hands out data in chunks. When work-item 0 reads slot 0, item 1 reads slot 1 and so on, one chunk serves them all: that's **coalescing**. When they read slots far apart, each needs its own chunk and most of every chunk is thrown away.

![Coalesced reads share one memory chunk; scattered reads need many](diagrams/05-coalescing.drawio.svg)

**Bank conflicts.** SLM is split into **banks**, like checkout lanes. When several work-items hit the same bank at once, they queue. Padding arrays slightly spreads them out.

**Register pressure.** If each work-item holds too many values, the GPU runs fewer work-items at once, or spills values back to slow memory.

## One memory, two chips

The CPU and GPU share RAM and its bandwidth, so splitting work between them doesn't double your speed the way a separate graphics card would. Chapter 18 tests exactly this.

## Before you go on

- Why does the model write faster in int8 than in fp16, with the same kernel design?
- What does "fetch once, use many times" mean for shelves, table and hands?
