# TileXe

TileXe is a tile-level kernel compiler for Intel Iris Xe that runs Qwen3-0.6B on its own generated kernels, with matching Triton kernels, run in Triton's CPU interpreter, as the answer key. Everything runs on one laptop.

In plain words: you write a program that produces fast code for a laptop's built-in graphics chip, use that code to run a small AI chat model on the laptop, and measure carefully how fast and how accurate it is. The point is to learn, by building it, why GPU code is fast or slow.

**New to GPUs, kernels or compilers?** Start with the [roadmap](docs/chapters/00-roadmap.md). It teaches everything from first principles in 22 short chapters, and tells you what to build after each one. Unfamiliar words are in the [glossary](docs/chapters/glossary.md).

## Four deliverables

1. **Kernel library** — the same kernels written in Triton (checked in its CPU interpreter) and in hand-tuned OpenCL for Iris Xe.
2. **Compiler** — a Python DSL with a tile IR, optimization passes and an OpenCL C backend, plus an optional autotuner.
3. **Inference engine** — loads Qwen3 from Hugging Face, quantizes it, and generates text using TileXe kernels.
4. **Benchmark and evaluation suite** — roofline, kernel, model and quality measurements with reproducible reports.

## Goals

- Understand, by building, how tile-level programming maps to work-items, sub-groups and shared memory on a GPU without matrix hardware.
- Learn a real tile language (Triton) well enough to write reference kernels, then build your own.
- Produce measured, reproducible numbers that go on a roofline model.

## Non-goals

- Beating llama.cpp or OpenVINO.
- Training, fine-tuning or serving many users.
- Running Triton on Iris Xe (unsupported), or on NVIDIA GPUs and cloud notebooks.
- Models above 2B parameters. Qwen3-1.7B is a stretch goal once 0.6B works.

## Plan

The work is split into twelve phases. Each phase ends with a **gate**: a check that must pass before you rely on that phase. The colours group phases into tracks (hand-written OpenCL kernels, the compiler, the model and engine, and the Triton reference), and an arrow means the phase it points to waits for the earlier phase's gate. Phase 11, autotuning, is optional. Details are in [section 5 of the blueprint](docs/tilexe_blueprint.md#5-phased-execution-plan).

![TileXe 12-phase plan](docs/tilexe-plan.drawio.svg)

## What you need

- A laptop with an Intel Iris Xe GPU, running Ubuntu 24.04. The plan was written for an i7-1355U with 16 GB of RAM.
- Python and basic programming. No GPU, compiler or machine-learning background is assumed.

## Learning path

The [roadmap](docs/chapters/00-roadmap.md) lists the 22 chapters in reading order and marks where each of the 12 phases gets built, from setting up the laptop to the final report.

## Status

Early stage — see the full project blueprint for architecture, phased execution plan and benchmark methodology: [docs/tilexe_blueprint.md](docs/tilexe_blueprint.md)
