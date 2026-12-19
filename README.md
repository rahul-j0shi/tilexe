# TileXe

TileXe is a tile-level kernel compiler for Intel Iris Xe that runs Qwen3-0.6B on its own generated kernels, with matching Triton kernels, run in Triton's CPU interpreter, as the answer key. Everything runs on one laptop.

In plain words: it's a program that writes fast code for a laptop's built-in graphics chip, uses that code to run a small AI chat model on the laptop, and measures carefully how fast and how accurate it is. You can install it and use it, or build it yourself from the chapters to learn why GPU code is fast or slow.

## Who it's for

People with an ordinary Intel laptop who want to understand GPU kernels, compilers and LLM inference by building and using a real one, for fun, for learning or for their profile. You don't need a gaming GPU, a cloud account or any paid service, and you don't need a GPU or machine-learning background: Python and basic programming are enough.

## Hardware it targets

| | Target |
| --- | --- |
| Graphics | Intel Iris Xe (the integrated GPU in 11th to 13th generation Core laptops) |
| RAM | 16 GB |
| Disk | About 10 GB free |
| OS | Ubuntu 24.04 |
| Tested on | i7-1355U, 16 GB, Ubuntu 24.04 |

Other Iris Xe laptops should work, and `tilexe doctor` tells you what differs on yours; your numbers will differ too. Windows, macOS, and discrete or NVIDIA GPUs are not supported.

## Quick start (planned)

The code is being built phase by phase, so these commands are the planned interface, not working yet:

```bash
git clone https://github.com/rahul-j0shi/tilexe && cd tilexe
make env                                     # virtual environment with pinned packages (system setup: docs/install.md)
tilexe doctor                                # is the Iris Xe visible, and is anything missing?
tilexe convert Qwen/Qwen3-0.6B --dtype int8  # download and convert the model on your machine
tilexe chat                                  # chat with it on your GPU
tilexe bench --quick                         # measure your laptop in a few minutes
```

`tilexe compile examples/matmul.py --dump-ir --dump-cl` shows one kernel going through the compiler. Model weights are never redistributed; `convert` fetches them from Hugging Face for you.

## Learn by building it

New to GPUs, kernels or compilers? The [roadmap](docs/chapters/00-roadmap.md) teaches everything from first principles in 22 short chapters with diagrams, and tells you what to build after each one, from setting up the laptop to the final release. Unfamiliar words are in the [glossary](docs/chapters/glossary.md).

## What's inside

1. **Kernel library** — the same kernels written in Triton (checked in its CPU interpreter) and in hand-tuned OpenCL for Iris Xe.
2. **Compiler** — a Python DSL with a tile IR, optimization passes and an OpenCL C backend, plus an optional autotuner.
3. **Inference engine** — loads Qwen3 from Hugging Face, quantizes it, and generates text using TileXe kernels.
4. **Benchmark and evaluation suite** — roofline, kernel, model and quality measurements with reproducible reports.

## What you'll learn

- How tile-level programming maps to work-items, sub-groups and shared memory on a GPU without matrix hardware.
- A real tile language (Triton), well enough to write reference kernels, and then how to build your own.
- How to produce measured, reproducible numbers and explain them with a roofline model.

## Non-goals

- Beating llama.cpp or OpenVINO.
- Training, fine-tuning or serving many users.
- Running Triton on Iris Xe (unsupported), or anything that needs an NVIDIA GPU or a cloud notebook.
- Models above 2B parameters. Qwen3-1.7B is a stretch goal once 0.6B works.

## Plan

The work is split into twelve phases. Each phase ends with a **gate**: a check that must pass before you rely on that phase. The colours group phases into tracks (hand-written OpenCL kernels, the compiler, the model and engine, and the Triton reference), and an arrow means the phase it points to waits for the earlier phase's gate. Phase 11, autotuning, is optional. Details are in [section 5 of the blueprint](docs/tilexe_blueprint.md#5-phased-execution-plan).

![TileXe 12-phase plan](docs/tilexe-plan.drawio.svg)

## Contributing (planned)

Once `tilexe bench --quick` exists, you'll be able to add your laptop's results to `results/community/` with a pull request, so others can compare machines. Problems are easiest to fix with the output of `tilexe doctor` attached.

## Status

Early stage — see the full project blueprint for architecture, phased execution plan and benchmark methodology: [docs/tilexe_blueprint.md](docs/tilexe_blueprint.md)
