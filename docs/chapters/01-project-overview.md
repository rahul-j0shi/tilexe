# Chapter 1: Project overview

**Prerequisites:** nothing. This chapter assumes no background.
**Blueprint coverage:** section 1 (overview), section 3 (architecture).

## Project summary

You are building a program that **writes fast code for your laptop's graphics chip**, and then using that code to **run a small AI chat model** on it.

That's TileXe. Everything else in the blueprint is either a piece of that program, or a way to check it works and measure how fast it is.

## What a language model computes

A language model like Qwen3 is, underneath, **a very long list of numbers** (called *weights*) plus **a recipe** for combining them with your input.

- Qwen3-0.6B has about 0.6 billion numbers. Qwen3-1.7B has about 1.7 billion.
- "Running the model" means: turn your text into numbers, then do the recipe, which is almost entirely **multiply two numbers and add the result to a running total**, billions of times.
- At the end you get a score for every possible next word. Pick one, add it to the text, repeat.

So the whole question of "how fast does the model run" becomes: **how fast can this machine do billions of multiply-adds, and how fast can it fetch the numbers it needs?**

![Running a model = turn text into numbers, then multiply-add, again and again](diagrams/01-what-running-a-model-means.drawio.svg)

## Why a GPU

Your laptop has two chips that can do maths:

- **CPU** (the i7-1355U): a few very clever workers (12 threads). Great at doing different things one after another.
- **GPU** (the Iris Xe): hundreds of simple workers that all do the same thing at the same time. Built for drawing pixels, but "do the same multiply-add on millions of numbers" is exactly what a model needs.

A small function that runs on the GPU, copied across many workers at once, is called a **kernel**. (Not the Linux kernel. Same word, different thing.)

## Why build a compiler

You *will* write kernels by hand first (chapter 10). But hand-written GPU code is long, fiddly and specific to one chip.

A **compiler** is a program that turns code written in an easy language into code the machine runs. TileXe's compiler lets you write a short Python description of a kernel, and it writes the long, fiddly GPU code for you.

The easy Python description is written in terms of **tiles**: small rectangular blocks of a big table of numbers. You'll meet tiles properly in chapter 7. For now: "tile-level kernel compiler" means "a compiler where you describe the work in blocks, and it works out which GPU worker does what."

## Deliverables

1. **A kernel library:** the same set of kernels written three ways (Triton, hand-written OpenCL, and TileXe-generated), so you can compare them.
2. **A compiler:** Python in, GPU code (OpenCL C) out.
3. **An inference engine:** loads Qwen3 and chats with you using TileXe's kernels. ("Inference" just means running a trained model, as opposed to training it.)
4. **A benchmark suite:** careful, repeatable speed and accuracy measurements.

## System overview

![TileXe: three paths that all feed one measuring harness](diagrams/01-three-paths.drawio.svg)

The NVIDIA part is a **reference**: Triton is a well-known tile compiler that can't run on Iris Xe, so you run it on a free cloud GPU (a T4 on Kaggle) to see how a professional tool does the same job on hardware with special matrix units.

## Success criteria

- Every kernel gives the same answer as a trusted reference (PyTorch).
- Your compiler's matmul is at least 80% as fast as your best hand-written one.
- Qwen3-1.7B chats coherently on the laptop's GPU.
- Every number you claim can be reproduced from a fresh copy of the repo.

What it is **not** trying to do: beat professional tools like llama.cpp, train models, or run big models. The goal is to **understand** why things are as fast as they are.

## How the chapters are organized

- **Part 1, Foundations (chapters 2–6):** numbers, GPUs, memory and measurement.
- **Part 2, Tile programming and kernel optimization (7–10):** tiles, Triton, precision and fast matmul by hand.
- **Part 3, The transformer workload (11–13):** how a language model works and the kernels it needs.
- **Part 4, The compiler (14–16):** DSL, IR, passes and autotuning.
- **Part 5, The inference engine (17–19):** loading Qwen3 and running it on your kernels.
- **Part 6, Evaluation and release (20–23):** Tensor Cores, verification, benchmarking and the final report.

## Review questions

- In your own words: what does "running a model" mostly consist of?
- Why might hundreds of simple workers beat a few clever ones for that job?
