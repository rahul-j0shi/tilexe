# Chapter 1: Project overview

**Prerequisites:** nothing. This chapter assumes no background.
**Blueprint coverage:** section 1 (overview), section 3 (architecture).

## Project summary

You are building a program that **writes fast code for a laptop's graphics chip**, and then using that code to **run a small AI chat model** on it.

That's TileXe. Everything else in the blueprint is either a piece of that program, or a way to check it works and measure how fast it is.

TileXe is open source. It's meant for anyone with an ordinary Iris Xe laptop who wants to learn how this works, for fun, for study or for a portfolio. Once it's built, anyone with a similar laptop can install it and use it.

You need a laptop with an Intel Iris Xe GPU running Ubuntu, and basic Python. The [README](../../README.md#hardware-it-targets) has the details.

## What a language model computes

A language model like **Qwen3** (a family of free, openly published AI chat models) is, underneath, **a very long list of numbers** (called *weights*) plus **a recipe** for combining them with your input.

- Qwen3-0.6B has about 0.6 billion numbers. Qwen3-1.7B has about 1.7 billion.
- "Running the model" means: turn your text into numbers, then do the recipe, which is almost entirely **multiply two numbers and add the result to a running total**, billions of times.
- At the end you get a score for every possible next word. Pick one, add it to the text, repeat.

So the whole question of "how fast does the model run" becomes: **how fast can this machine do billions of multiply-adds, and how fast can it fetch the numbers it needs?**

![Running a model = turn text into numbers, then multiply-add, again and again](diagrams/01-what-running-a-model-means.drawio.svg)

## Why a GPU

An Iris Xe laptop has two chips that can do maths. The numbers in these chapters come from the **reference laptop**, an i7-1355U with 16 GB of RAM:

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

They aren't four separate projects. They're layers of one program, joined at one seam: the engine never launches a kernel itself. It asks for named operations ("multiply these matrices", "normalize this row"), and a **kernel backend** supplies them. There are three: plain PyTorch on the CPU (the reference), your hand-written OpenCL kernels, and the kernels your compiler generates. So "how much faster are my kernels?" is one switch: run the same model with `--kernels torch`, then `--kernels opencl`, then `--kernels tilexe`. Chapter 17 builds this.

All four come together as one command, `tilexe`: `tilexe doctor` checks a laptop, `tilexe convert` prepares the model, `tilexe chat` talks to it, and `tilexe bench` measures the machine. You add each part as you build it.

## System overview

![TileXe: three paths that all feed one measuring harness](diagrams/01-three-paths.drawio.svg)

The Triton part is a **reference**: Triton is a well-known tile language that can't run on Iris Xe, so you run its kernels in Triton's interpreter on the laptop's CPU. That's slow, but it gives you an independent answer key for every kernel you write.

## Success criteria

- Every kernel gives the same answer as a trusted reference (PyTorch).
- Your compiler's matmul is at least 80% as fast as your best hand-written one.
- The model runs on your compiler's kernels and still gives the right answers, at least 80% as fast as on your hand-written ones.
- Qwen3-0.6B chats coherently on the laptop's GPU. (The bigger Qwen3-1.7B is a stretch goal at the end.)
- Every number you claim can be reproduced from a fresh copy of the repo.

What it is **not** trying to do: beat professional tools like llama.cpp, train models, or run big models. The goal is to **understand** why things are as fast as they are.

## Names you'll see

You don't need to know these yet. Each one is explained when it first matters.

| Name | What it is | Where it's used |
| --- | --- | --- |
| Iris Xe | The graphics chip (GPU) built into the laptop's Intel processor | everything runs on it |
| OpenCL | A standard way for a program to send work to a GPU | chapter 4 onwards |
| Triton | A popular Python language for writing GPU kernels in tiles, made for NVIDIA GPUs | chapters 8 and 13 |
| PyTorch | A Python maths library. Its answers are the "answer key" your kernels are checked against | from chapter 4 |
| Hugging Face | The website that hosts Qwen3's files, plus the Python libraries that load it | chapter 16 |
| llama.cpp | A popular, well-tuned program for running models like Qwen3. Used as a speed comparison | chapter 21 |

## What comes next

The [roadmap](00-roadmap.md) lists all 22 chapters in reading order and marks where each phase gets built.

## Review questions

- In your own words: what does "running a model" mostly consist of?
- Why might hundreds of simple workers beat a few clever ones for that job?
