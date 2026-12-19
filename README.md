# TileXe

TileXe is a tile-level kernel compiler for Intel Iris Xe that runs Qwen3-0.6B and Qwen3-1.7B on its own generated kernels, and compares them with matching Triton kernels running on NVIDIA Tensor Cores (free Kaggle T4).

In plain words: you write a program that produces fast code for a laptop's built-in graphics chip, use that code to run a small AI chat model on the laptop, and measure carefully how fast and how accurate it is. The point is to learn, by building it, why GPU code is fast or slow.

**New to GPUs, kernels or compilers?** Start with the [roadmap](docs/chapters/00-roadmap.md). It teaches everything from first principles in 23 short chapters, and tells you what to build after each one. Unfamiliar words are in the [glossary](docs/chapters/glossary.md).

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

The work is split into thirteen phases. Each phase ends with a **gate**: a check that must pass before you rely on that phase. The colours group phases into tracks (hand-written OpenCL kernels, the compiler, the model and engine, and the Triton reference), and an arrow means the phase it points to waits for the earlier phase's gate. Details are in [section 5 of the blueprint](docs/tilexe_blueprint.md#5-phased-execution-plan).

![TileXe 13-phase plan](docs/tilexe-plan.drawio.svg)

## What you need

- A laptop with an Intel Iris Xe GPU, running Ubuntu 24.04. The plan was written for an i7-1355U with 16 GB of RAM.
- Python and basic programming. No GPU, compiler or machine-learning background is assumed.
- A free Kaggle account, for the NVIDIA T4 runs in phase 12.

## Learning path

The [roadmap](docs/chapters/00-roadmap.md) lists the 23 chapters in reading order and marks where each of the 13 phases gets built, from setting up the laptop to the final report.

## Status

Early stage — see the full project blueprint for architecture, phased execution plan and benchmark methodology: [docs/tilexe_blueprint.md](docs/tilexe_blueprint.md)
