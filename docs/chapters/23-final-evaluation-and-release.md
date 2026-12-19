# Chapter 23: Final evaluation and release

**Prerequisites:** everything before.
**Blueprint coverage:** sections 11 (risks and gates), 12 (deliverables), phase 13.

You've built every part. This chapter turns it into a finished, reproducible project that someone else can check.

## Key figures

The blueprint lists 13 (F1–F13). The three headline ones for the README:

- the **matmul ladder**: GFLOPS per rung, against the roofline (chapter 10),
- **model speed** against the baselines (chapters 19, 22),
- the **T4**: fp16 vs fp32 `tl.dot` vs cuBLAS (chapter 20).

## Reporting rules

- Quote only your own measured numbers, with the hardware and commit named.
- Say "on an i7-1355U with Iris Xe" every time.
- Compare Iris Xe and the T4 by roofline fraction, not raw speed.
- State quantization differences beside every baseline.
- Credit Triton, Qwen, Hugging Face and llama.cpp. Share conversion scripts, not converted model files, and check the model licences.

## Decision gates

You've met these at the end of each build. In one place:

| Gate | After | Question | If no |
| --- | --- | --- | --- |
| G1 | phase 1 | does OpenCL see Iris Xe? | fix the driver, or use `pocl` and defer GPU numbers |
| G2 | phase 2 | ceilings measured with CV < 5%? | fix noise before anything else |
| G3 | phase 4 | best matmul ≥ 30% of peak? | investigate before building the compiler |
| G4 | phase 7 | generated matmul ≥ 60% of hand-written? | freeze the compiler; use hand-written kernels; report the gap |
| G5 | phase 9 | 1.7B int8 under 6 GB? | main model becomes 0.6B; try int4 |
| G6 | phase 10 | layers match Hugging Face? | fix correctness; no speed numbers yet |
| G7 | phase 12 | T4 available and `mma` in PTX? | use Colab; check fp16 inputs and shapes |

The likeliest surprise: **decode on Iris Xe may be no faster than the CPU.** That's not failure. It's the bandwidth finding from chapter 5, and the roofline explains it. Report it and put the emphasis on prefill.

![The 13 phases and the seven decision gates](diagrams/23-gates.drawio.svg)

## Build: phase 13

1. On a clean boot, plugged in, fixed power profile: `make bench-hw bench-kernels bench-model eval`. Each `make` target is a short name for one step, set up in the repo's `Makefile` (the target list is in blueprint section 4).
2. Run the baselines from chapter 22 on the same prompts.
3. `make report` builds `report.md` and every chart from the raw files.
4. Write the README, record a short terminal demo of the chat, and finish `docs/lessons.md`.
5. Tag `v1.0` and archive the results.

**Done when (phase 13 gate):** every claim traces back to a result file.

## Definition of done

- All 13 phase gates passed.
- Success criteria 1–8 (blueprint section 1) each marked met, or not met with the measured reason.
- `make env test bench-smoke` passes on a fresh clone.
- The report builds from the archived results, and the README is complete.

![Definition of done](diagrams/23-definition-of-done.drawio.svg)

## What you should now understand

When you can answer these without notes, you've learned what the project set out to teach:

- Why is single-token decode limited by memory bandwidth, and how does the roofline show it?
- What is a sub-group, what does a sub-group reduction replace, and how does tile size change SLM use?
- What does a tile language hide, and what does it cost when the compiler guesses wrong?
- How does one `tl.dot` become an `mma`, and what replaces it on hardware without matrix units?
- Why does quantizing the LM head matter for the 1.7B model?
- Which change in your matmul ladder gave the biggest gain on your roofline?

## Stretch goals

1. int8 activations with DP4A for prefill
2. int4 weights
3. rearranging weights into tile order
4. sampling on the GPU
5. a second backend (e.g. Vulkan), to show the IR isn't tied to OpenCL
6. building triton-cpu to compare with your CPU baseline

## Review questions

- Could a stranger clone your repo and get your numbers? What would they need?
- Which of your results surprised you most, and can you explain it with the roofline?
