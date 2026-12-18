# TileXe

TileXe is a tile-level kernel compiler for Intel Iris Xe that runs Qwen3-0.6B and Qwen3-1.7B on its own generated kernels, and compares them with matching Triton kernels running on NVIDIA Tensor Cores (free Kaggle T4).

## Four deliverables

1. **Kernel library** — the same kernels written in Triton (correctness locally, speed on a T4) and in hand-tuned OpenCL for Iris Xe.
2. **Compiler** — a Python DSL with a tile IR, optimization passes, an OpenCL C backend and an autotuner.
3. **Inference engine** — loads Qwen3 from Hugging Face, quantizes it, and generates text using TileXe kernels.
4. **Benchmark and evaluation suite** — roofline, kernel, model and quality measurements with reproducible reports.

## Goals

- Understand, by building, how tile-level programming maps to threads, sub-groups, shared memory and matrix hardware.
- See one `tl.dot` become a Tensor Core `mma` instruction in Triton's own compiler output.
- Produce measured, reproducible numbers that go on a roofline model.

## Non-goals

- Beating llama.cpp, OpenVINO or cuBLAS.
- Training, fine-tuning or serving many users.
- Running Triton on Iris Xe (unsupported).
- Models above 2B parameters.

## Plan

Thirteen phases, coloured by track, with each phase's exit gate and what it waits on. Details are in [section 5 of the blueprint](docs/tilexe_blueprint.md#5-phased-execution-plan).

![TileXe 13-phase plan](docs/tilexe-plan.drawio.svg)

## Learning path

New to GPUs, kernels or compilers? Start with the [roadmap](docs/chapters/00-roadmap.md). It retells the blueprint from first principles as 23 short chapters with diagrams, in reading order, and marks where each of the 13 phases gets built, from setting up the laptop to the final report.

## Status

Early stage — see the full project blueprint for architecture, phased execution plan and benchmark methodology: [docs/tilexe_blueprint.md](docs/tilexe_blueprint.md)
