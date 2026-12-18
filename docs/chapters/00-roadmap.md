# TileXe learning path: roadmap

These chapters are the TileXe blueprint (`docs/tilexe_blueprint.md`) retold from first principles, in the order you'll need them. Chapter 1 assumes nothing; chapter 23 covers everything in the blueprint. The blueprint stays the detailed reference; these chapters are the path through it.

## Chapter structure

- **Prerequisites:** which earlier chapters it builds on.
- **Blueprint coverage:** which blueprint sections and phases it explains.
- The ideas, each in plain words with a small example.
- **Build:** what to make now, mapped to a blueprint phase, with its exit gate. Concept-only chapters have no build section.
- **Review questions:** two questions. If you can answer them, move on.
- **Diagrams:** every step has a picture next to the idea it explains. Each one lives in `diagrams/` twice: a `.drawio.svg` that GitHub shows, and a `.drawio` file you can open and edit in draw.io (app.diagrams.net).

## Chapters

The 23 chapters fall into six parts. Each part depends only on the parts before it.

### Part 1: Foundations

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 1 | [Project overview](01-project-overview.md) | Goals, deliverables, the three paths, success criteria | – |
| 2 | [Tensors and matrix multiplication](02-tensors-and-matrix-multiplication.md) | Tensors, memory layout, matmul, FLOPs, GEMV, data types | – |
| 3 | [GPU architecture and the execution model](03-gpu-execution-model.md) | Kernels, work-items, sub-groups, work-groups | 1 (setup) |
| 4 | [OpenCL programming](04-opencl-programming.md) | Host, device, buffers, queues, JIT, profiling, first kernel | 1 |
| 5 | [The memory hierarchy and bandwidth](05-memory-hierarchy-and-bandwidth.md) | Global memory, SLM, registers, bandwidth, the decode limit | – |
| 6 | [Hardware characterization and the roofline model](06-roofline-model.md) | Peak compute, bandwidth, arithmetic intensity, roofline | 2 |

### Part 2: Tile programming and kernel optimization

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 7 | [Tiling](07-tiling.md) | Data reuse, tiled matmul, program instances, masks, reductions | – |
| 8 | [Triton: a tile-level language](08-triton-tile-language.md) | Triton operations, the interpreter, reference kernels | 3 (part) |
| 9 | [Numeric precision and quantization](09-precision-and-quantization.md) | fp16, bf16, fp32 accumulation, int8 with group scales | – |
| 10 | [Optimizing matmul and GEMV](10-matmul-and-gemv-optimization.md) | The optimization ladders, one technique per step | 4 |

### Part 3: The transformer workload

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 11 | [Transformer inference](11-transformer-inference.md) | Tokens, embedding, layers, logits, sampling, prefill, decode, KV cache | – |
| 12 | [The Qwen3 decoder layer](12-decoder-layer.md) | RMSNorm, attention, GQA, softmax, QK-norm, RoPE, SwiGLU, residuals | – |
| 13 | [Transformer kernels and operator fusion](13-transformer-kernels-and-fusion.md) | Every model kernel, work-group mapping, the fusion plan | 3 (rest), 5 |

### Part 4: The compiler

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 14 | [Compiler architecture: DSL, IR and lowering](14-compiler-architecture.md) | DSL, AST, tile IR, SSA, lowering, runtime | 6 |
| 15 | [Optimization passes and code generation](15-optimization-passes-and-codegen.md) | Pass pipeline, layout, ablation, code generation, caching | 7 |
| 16 | [Autotuning](16-autotuning.md) | Search, prune, time, cache the best configuration | 8 |

### Part 5: The inference engine

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 17 | [Model loading and weight conversion](17-model-loading-and-conversion.md) | Hugging Face files, safetensors, quantization, the `.tilexe` format | 9 |
| 18 | [The forward pass and numerical validation](18-forward-pass-validation.md) | Matching Hugging Face layer by layer | 10 |
| 19 | [The inference engine and runtime scheduling](19-inference-engine.md) | Generation loop, graph fusion, host overhead, chat CLI | 11 |

### Part 6: Evaluation and release

| # | Chapter | Covers | Blueprint phase |
| --- | --- | --- | --- |
| 20 | [Triton on NVIDIA Tensor Cores](20-triton-on-tensor-cores.md) | The T4, fp16 vs fp32, from `tl.dot` down to `mma` | 12 |
| 21 | [Verification and testing](21-verification-and-testing.md) | Verification levels, tolerances, perplexity | 10, 11, 13 |
| 22 | [Benchmark methodology](22-benchmark-methodology.md) | Protocol, statistics, baselines, sources of error | 13 |
| 23 | [Final evaluation and release](23-final-evaluation-and-release.md) | Final run, report, decision gates, definition of done | 13 |

## Phase-to-chapter map

| Phase | Name | Chapters |
| --- | --- | --- |
| 1 | Probe and environment | 3, 4 |
| 2 | Hardware limits | 5, 6 |
| 3 | Triton reference kernels | 7, 8, then 13 for the model kernels |
| 4 | OpenCL matmul and GEMV ladders | 9, 10 |
| 5 | Remaining OpenCL kernels | 11, 12, 13 |
| 6 | DSL, IR and runtime | 14 |
| 7 | Passes and codegen | 15 |
| 8 | Autotuner | 16 |
| 9 | Loader and quantizer | 9, 17 |
| 10 | Qwen3 forward pass | 18, 21 |
| 11 | Engine, fusion, scheduling | 19 |
| 12 | Triton on the T4 | 20 |
| 13 | Final benchmarks and report | 21, 22, 23 |

## Learning path

![The learning path: six parts, each builds on the ones before](diagrams/00-learning-path.drawio.svg)

## Phases that can run out of order

Some phases don't depend on the OpenCL kernel work, so you can do them out of order: chapter 17 (phase 9) needs only phase 1; chapter 20 (phase 12) needs only phase 3; chapter 14 (phase 6) can start after phase 1, though it reads more easily after chapter 10.

![Phase order, and the phases that can run early](diagrams/23-phase-order.drawio.svg)

## Phase completion checklist

Run the tests, commit and tag (`phase-N-done`), write what surprised you in `docs/lessons.md`, and add the phase's best chart to the README.
