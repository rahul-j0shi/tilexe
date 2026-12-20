# Chapter 22: Final evaluation and release

**Prerequisites:** everything before.
**Blueprint coverage:** sections 11 (risks and gates), 12 (deliverables), phase 12.

You've built every part. This chapter turns it into a finished, reproducible project that someone else can check, and an open-source tool that someone else with a similar laptop can install and use.

## Key figures

The blueprint lists 10 (F1–F10). The three headline ones for the README:

- the **matmul ladder**: GFLOPS per rung, against the roofline (chapter 10),
- **model speed** on each kernel backend and against llama.cpp (chapters 17, 18, 21),
- the **pass ablation**: what each compiler pass is worth (chapter 15).

## Reporting rules

- Quote only your own measured numbers, with the hardware and commit named.
- Name the laptop every time, as in "on an i7-1355U with Iris Xe".
- State quantization differences beside every baseline.
- Credit Triton, Qwen, Hugging Face and llama.cpp. Share conversion scripts, not converted model files, and check the model licences.

## Decision gates

You've met these at the end of each build. In one place:

| Gate | After | Question | If no |
| --- | --- | --- | --- |
| G1 | phase 1 | does OpenCL see Iris Xe? | fix the driver, or use `pocl` and defer GPU numbers |
| G2 | phase 2 | ceilings measured with CV < 5%? | fix noise before anything else |
| G3 | phase 4 | best matmul ≥ 30% of peak? | investigate before building the compiler |
| G4 | phase 7 | generated matmul ≥ 60% of hand-written? | freeze the compiler; keep the engine on `opencl`; report the gap |
| G5 | phase 9 | layers match Hugging Face? | fix correctness; no speed numbers yet |

The likeliest surprise: **decode on Iris Xe may be no faster than the CPU.** That's not failure. It's the bandwidth finding from chapter 5, and the roofline explains it. Report it and put the emphasis on prefill.

![The 12 phases and the five decision gates](diagrams/22-gates.drawio.svg)

## Build: phase 12

1. **Plug in the compiler.** Write the `tilexe` backend: your generated kernels behind the ops interface, with any operation the compiler can't produce yet handed to `opencl` (the report lists which). Check `tilexe` against `opencl` and `torch` one operation at a time, move operations over with the layer diff after each (chapter 17), then run the model-level checks from chapter 20 on `tilexe`.
2. On a clean boot, plugged in, fixed power profile: `make bench-hw bench-kernels bench-model eval`, with `KERNELS=torch,opencl,tilexe` so every model benchmark runs on all three backends. Each `make` target is a short name for one step, set up in the repo's `Makefile` (the target list is in blueprint section 4).
3. Run the baselines from chapter 21 on the same prompts.
4. `make report` builds `report.md` and every chart from the raw files.
5. Package it: `pip install -e .` gives the `tilexe` command; write `docs/install.md` (every step from a fresh Ubuntu 24.04) and `docs/troubleshooting.md`; add `CONTRIBUTING.md` (the MIT `LICENSE` is already in the repo).
6. Run the **clean-account install test**: make a new user account on the laptop (or borrow a second Iris Xe laptop), follow `docs/install.md` word for word, then run `tilexe doctor`, `tilexe convert`, `tilexe chat` and `tilexe bench --quick`. Every step that needed something not written down is a fix to the docs.
7. Write the README, record a short terminal demo of the chat, and finish `docs/lessons.md`.
8. Tag `v1.0` and archive the results.

**Done when (phase 12 gate):** the model-level checks pass on `tilexe`, every claim traces back to a result file, and the clean-account install test passes.

## The release: what other people get

| Command | What it does |
| --- | --- |
| `tilexe doctor` | checks the laptop and says how to fix what's missing |
| `tilexe convert` | downloads Qwen3-0.6B and converts it locally |
| `tilexe chat` | chats on the laptop's Iris Xe, on hand-written or generated kernels (`--kernels`) |
| `tilexe bench --quick` | measures the laptop in a few minutes |
| `tilexe compile` | shows a kernel going through the compiler |

Supported: Intel Iris Xe laptops on Ubuntu 24.04 with 16 GB of RAM, tested on the reference laptop. Not supported: Windows, macOS, discrete or NVIDIA GPUs. People can add their `tilexe bench --quick` results to `results/community/` by pull request, so the README can show how different laptops compare. Anyone who wants to learn rather than just use it follows these chapters, with the repo's `phase-N-done` tags as checkpoints.

## Definition of done

- Every phase gate passed (phase 11 only if you did it).
- Success criteria 1–8 (blueprint section 1) each marked met, or not met with the measured reason.
- The clean-account install test passes, and `make env test bench-smoke` passes on a fresh clone.
- The report builds from the archived results, and the README is complete.

![Definition of done](diagrams/22-definition-of-done.drawio.svg)

## What you should now understand

When you can answer these without notes, you've learned what the project set out to teach:

- Why is single-token decode limited by memory bandwidth, and how does the roofline show it?
- What is a sub-group, what does a sub-group reduction replace, and how does tile size change SLM use?
- What does a tile language hide, and what does it cost when the compiler guesses wrong?
- What replaces a matrix-multiply unit on hardware that has none, and what does that cost?
- Why does quantizing the LM head matter for the 0.6B model?
- Which change in your matmul ladder gave the biggest gain on your roofline?

## Stretch goals

1. Qwen3-1.7B: the same code on a model three times bigger. It must convert and load under 6 GB of RAM; if not, try int4
2. int8 activations with DP4A for prefill
3. int4 weights
4. rearranging weights into tile order
5. sampling on the GPU

## Review questions

- Could a stranger clone the repo and get the same numbers? What would they need?
- Which of your results surprised you most, and can you explain it with the roofline?
