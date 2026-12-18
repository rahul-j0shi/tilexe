# Chapter 3: GPU architecture and the execution model

**Prerequisites:** chapters 1–2.
**Blueprint coverage:** section 2 (hardware), section 13 (GPU terms), phase 1 (setup part).

Chapter 2 showed a matmul is millions of independent multiply-adds. Independent means they can all happen at the same time. That's what a GPU is for.

## CPU and GPU on the target laptop

| | CPU: i7-1355U | GPU: Iris Xe |
| --- | --- | --- |
| Workers | 10 cores, 12 threads | 96 **EUs** (execution units), each running several lanes |
| Style | Each core does its own thing | Many lanes do the same instruction together |
| Memory | System RAM | **The same** system RAM (shared, no separate GPU memory) |

The GPU being "integrated" means it shares RAM with the CPU. Good: no copying. Bad: they compete for the same memory speed.

![A few clever workers versus many simple ones](diagrams/03-cpu-vs-gpu.drawio.svg)

## Kernels

As chapter 1 said, a **kernel** is a small function you write once, and the GPU runs it many times in parallel, each copy on different data.

Example: add two vectors of 1 million numbers. The kernel is "I am worker number `i`; I compute `c[i] = a[i] + b[i]`." Launch it with 1 million workers. Done.

## Execution hierarchy

GPUs organise workers in three levels. Learn these now; everything later uses them.

1. **Work-item:** one worker running one copy of the kernel. (CUDA calls it a *thread*.)
2. **Sub-group:** 8, 16 or 32 work-items that run **in lockstep**, the same instruction at the same moment, like rowers in a boat. They can pass values to each other very cheaply. (CUDA: *warp*.)
3. **Work-group:** a bigger team, made of several sub-groups. Members can share a small fast scratch memory and wait for each other (a **barrier**). (CUDA: *block*.)

The whole launch is a grid of work-groups.

![How GPU workers are organised (CUDA names in brackets)](diagrams/03-worker-hierarchy.drawio.svg)

Why lockstep matters: if half a sub-group takes an `if` branch and half doesn't, both halves wait for each other. Keep neighbouring work-items doing the same thing.

## The comparison GPU: NVIDIA T4

Iris Xe has no special matrix hardware. NVIDIA GPUs have **Tensor Cores**: circuits that multiply a small block of numbers (like 16×8 by 8×8) in one instruction. You'll rent a free T4 on Kaggle in chapter 20 to see what that buys. Your laptop has no NVIDIA GPU, so all Tensor Core work happens there.

Iris Xe's closest thing is **DP4A**: one instruction that multiplies four pairs of int8 numbers and adds them up. Chapter 10 uses it.

## Build: environment setup (phase 1, part 1)

Blueprint section 4 has the exact commands. In plain steps:

1. Install the Intel OpenCL driver and tools (`intel-opencl-icd`, `clinfo`, `intel-gpu-tools`).
2. Add yourself to the `render` group so you can use the GPU without root. Log out and back in.
3. Run `clinfo`. It must list the Iris Xe. Note: number of compute units, max clock, local memory size, sub-group sizes, and whether these extensions appear: `cl_khr_fp16`, `cl_intel_subgroups`, `cl_khr_integer_dot_product`.
4. Make a Python virtual environment and install the packages, including **CPU-only** PyTorch (the normal one is gigabytes bigger).
5. Run `lscpu`, `free -h`, `df -h /` and `sudo dmidecode -t memory`, and write down what you see.

**Done when:** `clinfo` lists the Iris Xe.
**If it doesn't (gate G1):** check the render group, kernel version and driver package; as a last resort use `pocl` (OpenCL on the CPU) so you can keep learning.

![Phase 1, first half: get the machine ready](diagrams/03-phase1-setup.drawio.svg)

## Review questions

- What's the difference between a sub-group and a work-group?
- Why does sharing RAM with the CPU help in one way and hurt in another?
