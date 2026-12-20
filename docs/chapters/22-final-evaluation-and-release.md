# Chapter 22: Final evaluation and release

*You need: everything before. Blueprint: sections 11 and 12, phase 12.*

Every part is built. This chapter turns them into a finished project that a stranger can check, and a tool that anyone with a similar laptop can install.

## Build: phase 12

1. **Plug in the compiler.** Write the `tilexe` backend: your generated kernels behind the ops interface, with any operation the compiler can't produce yet handed to `opencl` (the report lists which). Check `tilexe` against `opencl` and `torch` one operation at a time, move operations over with a layer diff after each (chapter 17), then run chapter 20's model checks on `tilexe`.
2. On a clean boot, plugged in, power profile fixed, run `make bench-hw bench-kernels bench-model eval` with `KERNELS=torch,opencl,tilexe`, so every model benchmark runs on all three backends. (Each `make` target is a short name for one step, defined in the repository's `Makefile`; the list is in blueprint section 4.)
3. Run chapter 21's baselines on the same prompts.
4. `make report` builds `report.md` and every chart from the raw files.
5. Package it: `pip install -e .` gives the `tilexe` command. Write `docs/install.md` (every step from a fresh Ubuntu 24.04) and `docs/troubleshooting.md`, and add `CONTRIBUTING.md`. The MIT `LICENSE` is already there.
6. Run the **clean-account install test**: create a new user account on the laptop (or borrow a second Iris Xe laptop), follow `docs/install.md` word for word, then run `tilexe doctor`, `tilexe convert`, `tilexe chat` and `tilexe bench --quick`. Every step that needed something unwritten is a fix to the docs.
7. Write the README, record a short terminal demo of the chat, and finish `docs/lessons.md`.
8. Tag `v1.0` and archive the results.

**Done when (phase 12 gate):** the model checks pass on `tilexe`, every claim traces to a result file, and the clean-account install test passes.

## The three headline charts

The blueprint lists ten figures. The README leads with three:

- the **matmul ladder**: GFLOPS per rung, against the roofline (chapter 10);
- **model speed** on each kernel backend, and against llama.cpp (chapters 17, 18 and 21);
- the **pass ablation**: what each compiler pass is worth (chapter 15).

## Honest reporting

- Quote only numbers you measured, naming the hardware and the commit.
- Name the laptop every time: "on an i7-1355U with Iris Xe".
- State quantization differences beside every baseline.
- Credit Triton, Qwen, Hugging Face and llama.cpp. Share conversion scripts, never converted model files, and check the model licences.

The likeliest surprise: **decode on Iris Xe may be no faster than on the CPU.** That's not failure. It's chapter 5's bandwidth ceiling, and the roofline explains it. Report it, and lead with prefill.

## The five gates, together

| Gate | After | Question | If not |
| --- | --- | --- | --- |
| G1 | phase 1 | does OpenCL see the Iris Xe? | fix the driver, or use `pocl` and defer GPU numbers |
| G2 | phase 2 | limits measured with CV under 5%? | fix the noise before anything else |
| G3 | phase 4 | best matmul at least 30% of peak? | investigate before building the compiler |
| G4 | phase 7 | generated matmul at least 60% of hand-written? | freeze the compiler, keep the engine on `opencl`, report the gap |
| G5 | phase 9 | layers match Hugging Face? | fix correctness; no speed numbers yet |

![The 12 phases and the five decision gates](diagrams/22-gates.drawio.svg)

## What other people get

| Command | What it does |
| --- | --- |
| `tilexe doctor` | checks the laptop and explains how to fix what's missing |
| `tilexe convert` | downloads Qwen3-0.6B and converts it locally |
| `tilexe chat` | chats on the laptop's Iris Xe, on hand-written or generated kernels (`--kernels`) |
| `tilexe bench --quick` | measures the laptop in a few minutes |
| `tilexe compile` | shows a kernel passing through the compiler |

It supports Intel Iris Xe laptops on Ubuntu 24.04 with 16 GB of RAM, and is tested on the reference laptop; not Windows, macOS, or separate or NVIDIA GPUs. People can add their `tilexe bench --quick` results to `results/community/` by pull request, so the README can compare laptops. Anyone who'd rather learn than just use it follows these chapters, with the repository's `phase-N-done` tags as checkpoints.

## Definition of done

- Every phase gate passed (phase 11 only if you did it).
- Success criteria 1–8 (blueprint section 1) each marked met, or not met with the measured reason.
- The clean-account install test passes, and `make env test bench-smoke` passes on a fresh clone.
- The report builds from the archived results, and the README is complete.

![Definition of done](diagrams/22-definition-of-done.drawio.svg)

## What you now understand

If you can answer these without notes, you've learned what the project set out to teach:

- Why is writing one token at a time limited by memory bandwidth, and how does the roofline show it?
- What is a sub-group, what does a sub-group reduction replace, and how does tile size change SLM use?
- What does a tile language hide, and what does it cost when the compiler guesses wrong?
- What takes the place of a matrix unit on hardware that has none, and what does that cost?
- Why does quantizing the LM head matter for the 0.6B model?
- Which rung of your matmul ladder gave the biggest gain on your roofline?

## Where to go next

1. Qwen3-1.7B: the same code on a model three times larger. It must convert and load under 6 GB of RAM; if not, try int4.
2. int8 activations with DP4A, for faster prefill.
3. int4 weights.
4. Rearranging weights into tile order.
5. Choosing the next token on the GPU.
