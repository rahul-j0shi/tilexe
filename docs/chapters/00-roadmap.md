# TileXe roadmap: from zero to a finished project

This is the path through the TileXe blueprint (`docs/tilexe_blueprint.md`), one step at a time. Chapter 1 assumes no background. By chapter 23 you have built and measured everything the blueprint describes.

## How to use it

Read the chapters in order. Some chapters end with a **Build** section: that is a blueprint phase to complete before you read on. Each phase ends with a check that tells you it's done, and seven of those checks are **decision gates** (G1 to G7) that can change the plan if they fail. Chapters without a Build section teach the ideas the next build needs.

Every chapter starts with its prerequisites and ends with two review questions. If you can answer them, move on. If a word stops you, look it up in the [glossary](glossary.md).

![The learning path: six parts, each builds on the ones before](diagrams/00-learning-path.drawio.svg)

## The path

### Part 1: Foundations

1. [Project overview](01-project-overview.md): what TileXe is and what counts as success.
2. [Tensors and matrix multiplication](02-tensors-and-matrix-multiplication.md): the maths the model runs.
3. [GPU architecture and the execution model](03-gpu-execution-model.md): how a GPU splits work. **Build phase 1, part 1:** set up the laptop (gate G1).
4. [OpenCL programming](04-opencl-programming.md): your first kernel. **Build phase 1, part 2:** probe the GPU.
5. [The memory hierarchy and bandwidth](05-memory-hierarchy-and-bandwidth.md): why fetching numbers is often the real limit.
6. [Hardware characterization and the roofline model](06-roofline-model.md): measure your chip's ceilings. **Build phase 2** (gate G2).

### Part 2: Tile programming and kernel optimization

7. [Tiling](07-tiling.md): split big work into blocks that reuse data.
8. [Triton: a tile-level language](08-triton-tile-language.md): write reference kernels. **Build phase 3, part 1.**
9. [Numeric precision and quantization](09-precision-and-quantization.md): fp16, bf16 and int8.
10. [Optimizing matmul and GEMV](10-matmul-and-gemv-optimization.md): make them fast by hand. **Build phase 4** (gate G3).

### Part 3: The transformer workload

11. [Transformer inference](11-transformer-inference.md): what the model does with your text.
12. [The Qwen3 decoder layer](12-decoder-layer.md): every piece of one layer.
13. [Transformer kernels and operator fusion](13-transformer-kernels-and-fusion.md): a kernel for each piece. **Finish phase 3, then build phase 5.**

### Part 4: The compiler

14. [Compiler architecture: DSL, IR and lowering](14-compiler-architecture.md): Python in, OpenCL out. **Build phase 6.**
15. [Optimization passes and code generation](15-optimization-passes-and-codegen.md): make the generated code fast. **Build phase 7** (gate G4).
16. [Autotuning](16-autotuning.md): let the computer pick the best settings. **Build phase 8.**

### Part 5: The inference engine

17. [Model loading and weight conversion](17-model-loading-and-conversion.md): get Qwen3's weights into your format. **Build phase 9** (gate G5).
18. [The forward pass and numerical validation](18-forward-pass-validation.md): match Hugging Face exactly. **Build phase 10** (gate G6).
19. [The inference engine and runtime scheduling](19-inference-engine.md): chat with the model, then cut overhead. **Build phase 11.**

### Part 6: Evaluation and release

20. [Triton on NVIDIA Tensor Cores](20-triton-on-tensor-cores.md): the same kernels on a T4. **Build phase 12** (gate G7).
21. [Verification and testing](21-verification-and-testing.md): every correctness check in one place.
22. [Benchmark methodology](22-benchmark-methodology.md): how to get numbers you can trust.
23. [Final evaluation and release](23-final-evaluation-and-release.md): the final run and report. **Build phase 13.** The project is done.

## Phases you can do early

Three phases don't depend on the kernel work, so you can take them out of order for a change of pace:

- Phase 9 (chapter 17) needs only phase 1.
- Phase 12 (chapter 20) needs only phase 3.
- Phase 6 (chapter 14) can start after phase 1, though it reads more easily after chapter 10.

![Phase order, and the phases that can run early](diagrams/23-phase-order.drawio.svg)

## Where the code goes

All the code lives in one repo, laid out as in blueprint section 4. You create each folder in the phase that first needs it:

![Where the code goes: each folder, and the phase that fills it](diagrams/00-repo-map.drawio.svg)

## Working habits

Use seeded random inputs, so a run gives the same numbers every time and a failure can be replayed. Commit after each working step.

At the end of each phase:

1. Run the tests.
2. Commit, and tag it `phase-N-done`.
3. Write what surprised you in `docs/lessons.md`. It becomes your write-up later.
4. Add the phase's best chart to the README.

## Diagrams

Each diagram is in `diagrams/` twice: a `.drawio.svg` that GitHub shows, and a `.drawio` file you can open and edit at app.diagrams.net.
