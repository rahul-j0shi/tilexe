# TileXe learning path: roadmap

These chapters are the TileXe blueprint (`docs/tilexe_blueprint.md`) retold from first principles, in the order you'll need them. Chapter 1 assumes nothing; chapter 23 covers everything in the blueprint. The blueprint stays the detailed reference; these chapters are the path through it.

## How each chapter works

- **You need:** which earlier chapters it builds on.
- **Serves blueprint:** which blueprint sections and phases it explains.
- The ideas, each in plain words with a small example.
- **Build:** what to make now, mapped to a blueprint phase, with its exit gate. Concept-only chapters have no build section.
- **Check yourself:** two questions. If you can answer them, move on.
- **Diagrams:** every step has a picture next to the idea it explains. Each one lives in `diagrams/` twice: a `.drawio.svg` that GitHub shows, and a `.drawio` file you can open and edit in draw.io (app.diagrams.net).

## The chapters

| # | Chapter | In one line | Blueprint phase |
| --- | --- | --- | --- |
| 1 | [The big picture](01-the-big-picture.md) | What you're building and why, in plain words | – |
| 2 | [Numbers, tensors and matrix multiply](02-numbers-tensors-matmul.md) | Tensors, shapes, matmul, FLOPs, dtypes | – |
| 3 | [CPU, GPU and kernels](03-cpu-gpu-and-kernels.md) | Why GPUs, what a kernel is, work-items, sub-groups, work-groups | 1 (setup) |
| 4 | [Talking to the GPU with OpenCL](04-talking-to-the-gpu-opencl.md) | Host, device, buffers, queues, JIT, profiling; first kernel | 1 |
| 5 | [Memory decides speed](05-memory-decides-speed.md) | Global, SLM, registers; bandwidth; the decode ceiling | – |
| 6 | [Measuring the hardware and the roofline](06-measuring-the-hardware-roofline.md) | Peak compute, bandwidth, arithmetic intensity, the roofline | 2 |
| 7 | [Tiles](07-tiles.md) | Tiles, reuse, tiled matmul, program instances, masks, reductions | – |
| 8 | [Triton, a tile language](08-triton-a-tile-language.md) | Triton's words, the interpreter, reference kernels | 3 (part) |
| 9 | [Smaller numbers](09-smaller-numbers-precision-quantization.md) | fp16, bf16, fp32 totals, int8 quantization with scales | – |
| 10 | [The matmul and GEMV ladders](10-the-matmul-ladder.md) | Hand-optimising matmul one idea at a time | 4 |
| 11 | [How a language model works](11-how-a-language-model-works.md) | Tokens, embedding, layers, logits, sampling, prefill, decode, KV cache | – |
| 12 | [Inside one layer](12-inside-one-layer.md) | RMSNorm, attention, GQA, softmax, QK-norm, RoPE, SwiGLU, residual | – |
| 13 | [The other kernels](13-the-other-kernels.md) | Norm, softmax, RoPE, attention, SwiGLU kernels; fusion plan | 3 (rest), 5 |
| 14 | [What a compiler is](14-what-a-compiler-is.md) | DSL, AST, IR, SSA, lowering, runtime | 6 |
| 15 | [Compiler passes](15-compiler-passes.md) | The pass pipeline, layout, ablation, codegen, caching | 7 |
| 16 | [Autotuning](16-autotuning.md) | Search, prune, time, cache the best config | 8 |
| 17 | [Loading Qwen3](17-loading-qwen3.md) | Hugging Face, safetensors, one tensor at a time, the `.tilexe` file | 9 |
| 18 | [The forward pass](18-the-forward-pass.md) | Matching Hugging Face layer by layer | 10 |
| 19 | [The engine](19-the-engine.md) | Generation loop, graph fusion, host overhead, chat CLI | 11 |
| 20 | [Triton on Tensor Cores](20-triton-on-tensor-cores.md) | The T4, fp16 vs fp32, following `tl.dot` down to `mma` | 12 |
| 21 | [Proving it is correct](21-proving-it-is-correct.md) | Six levels of checks, tolerances, perplexity | 10, 11, 13 |
| 22 | [Benchmarking honestly](22-benchmarking-honestly.md) | Protocol, statistics, baselines, traps | 13 |
| 23 | [Finishing the project](23-finishing-the-project.md) | Final run, report, honesty rules, gates, definition of done | 13 |

## Where each blueprint phase is taught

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

## The shape of the journey

![The learning path: six stretches, each ends with something built](diagrams/00-learning-path.drawio.svg)

## If you want a change of pace

Some phases don't depend on the OpenCL kernel work, so you can do them out of order: chapter 17 (phase 9) needs only phase 1; chapter 20 (phase 12) needs only phase 3; chapter 14 (phase 6) can start after phase 1, though it reads more easily after chapter 10.

![Phase order, and the phases you can do early for a change of pace](diagrams/23-phase-order.drawio.svg)

## After every phase

Run the tests, commit and tag (`phase-N-done`), write what surprised you in `docs/lessons.md`, and add the phase's best chart to the README.
