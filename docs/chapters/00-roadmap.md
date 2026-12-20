# TileXe roadmap

Twenty-two short chapters take you from "what is a matrix?" to a working AI chat model running on your laptop's graphics chip, on code you wrote and measured yourself. Chapter 1 assumes no background, and every new word is explained where it first appears.

## How to read it

Read in order. Most chapters teach one idea; some end with a **Build** section, a phase of the project to finish before reading on. Each phase ends with a check that says it's done, and five of those checks are **gates** (G1 to G5): if one fails, it changes the plan rather than just the code. Every chapter closes with two questions. If you can answer them, move on.

![The learning path: six parts, each builds on the ones before](diagrams/00-learning-path.drawio.svg)

## The path

### Part 1: The machine

1. [Project overview](01-project-overview.md): what you're building, and why.
2. [Tensors and matrix multiplication](02-tensors-and-matrix-multiplication.md): the maths a model runs.
3. [GPU architecture](03-gpu-execution-model.md): how a GPU divides work. **Build phase 1, part 1:** set up the laptop (gate G1).
4. [OpenCL programming](04-opencl-programming.md): your first kernel. **Build phase 1, part 2:** probe the GPU.
5. [Memory and bandwidth](05-memory-hierarchy-and-bandwidth.md): why fetching numbers is the real limit.
6. [The roofline](06-roofline-model.md): measure the chip's two limits. **Build phase 2** (gate G2).

### Part 2: Fast kernels by hand

7. [Tiling](07-tiling.md): cut big work into blocks that reuse data.
8. [Triton](08-triton-tile-language.md): a tile language, used as an answer key. **Build phase 3, part 1.**
9. [Precision and quantization](09-precision-and-quantization.md): smaller numbers, faster model.
10. [Optimizing matmul and GEMV](10-matmul-and-gemv-optimization.md): climb the ladder. **Build phase 4** (gate G3).

### Part 3: What the model needs

11. [Transformer inference](11-transformer-inference.md): what the model does with your text.
12. [The decoder layer](12-decoder-layer.md): every piece of one layer.
13. [Model kernels and fusion](13-transformer-kernels-and-fusion.md): a kernel for each piece. **Finish phase 3, then build phase 5.**

### Part 4: The compiler

14. [DSL, IR and lowering](14-compiler-architecture.md): Python in, OpenCL out. **Build phase 6.**
15. [Passes and code generation](15-optimization-passes-and-codegen.md): make generated code fast. **Build phase 7** (gate G4).

### Part 5: The engine

16. [Loading the model](16-model-loading-and-conversion.md): Qwen3-0.6B's weights in your own format. **Build phase 8.**
17. [The forward pass](17-forward-pass-validation.md): match the real model exactly. **Build phase 9** (gate G5).
18. [The inference engine](18-inference-engine.md): chat, then cut the overhead. **Build phase 10.**

### Part 6: Proof and release

19. [Autotuning](19-autotuning.md): let the computer pick settings. **Build phase 11, optional.**
20. [Verification](20-verification-and-testing.md): every correctness check in one place.
21. [Benchmarking](21-benchmark-methodology.md): numbers you can trust.
22. [Release](22-final-evaluation-and-release.md): the final run, the report, the release. **Build phase 12.**

## You don't have to go strictly in order

- Phase 8 (chapter 16) needs only phase 1.
- Phase 6 (chapter 14) can start after phase 1, though it reads better after chapter 10.
- The compiler (Part 4) and the engine (Part 5) don't wait for each other. The engine runs on your hand-written kernels first, and the compiler's kernels join it in phase 12. If the compiler gets stuck, read Part 5 and come back.

![Phase order, and the phases that can run early](diagrams/22-phase-order.drawio.svg)

## Where the code goes

Everything lives in one repository (layout in blueprint section 4). Create each folder in the phase that first needs it.

![Where the code goes: each folder, and the phase that fills it](diagrams/00-repo-map.drawio.svg)

## Habits

Use seeded random inputs, so every run gives the same numbers and any failure can be replayed. Commit after each working step. At the end of each phase: run the tests, commit and tag `phase-N-done`, write what surprised you in `docs/lessons.md` (it becomes your write-up), and add the phase's best chart to the README.

Every diagram is in `diagrams/` twice: a `.drawio.svg` that GitHub displays, and a `.drawio` you can edit at app.diagrams.net.
