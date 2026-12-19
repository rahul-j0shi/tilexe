# Chapter 3: GPU architecture and the execution model

**Prerequisites:** chapters 1–2.
**Blueprint coverage:** section 2 (hardware), section 13 (GPU terms), phase 1 (setup part).

Chapter 2 showed a matmul is millions of independent multiply-adds. Independent means they can all happen at the same time. That's what a GPU is for.

## CPU and GPU on the reference laptop

| | CPU: i7-1355U | GPU: Iris Xe |
| --- | --- | --- |
| Workers | 10 cores, 12 threads | 96 **EUs** (execution units), each working on several numbers at once |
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

## Matrix hardware, and why Iris Xe has none

Many bigger GPUs have special circuits that multiply a whole small block of numbers in one instruction. NVIDIA calls them **Tensor Cores**. Iris Xe has none, so on an Iris Xe laptop a matmul is many ordinary multiply-adds, and making that fast is chapter 10's job. You'll see Tensor Cores mentioned a lot in GPU writing; this project doesn't need them.

Iris Xe's closest thing is **DP4A**: one instruction that multiplies four pairs of int8 numbers and adds them up. Chapter 10 uses it.

## Build: environment setup (phase 1, part 1)

These are the commands from blueprint section 4, with what each part does.

```bash
# 1. The GPU driver for OpenCL, the clinfo checker, build tools and a GPU monitor
sudo apt update
sudo apt install -y intel-opencl-icd ocl-icd-libopencl1 opencl-headers clinfo \
  build-essential cmake git python3-venv python3-dev intel-gpu-tools

# 2. Let your user talk to the GPU without sudo. Log out and back in afterwards.
sudo usermod -aG render,video $USER

# 3. Check the GPU is visible. The output must list the Iris Xe.
clinfo | head -n 40

# 4. A Python virtual environment: a private folder of packages for this project
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install numpy scipy pandas matplotlib pytest pyopencl
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch, much smaller
pip install transformers safetensors huggingface_hub tokenizers
pip install triton
export HF_HOME=$HOME/hf_cache        # keep model downloads in one folder you can delete
pip freeze > requirements.lock       # record exact versions

# 5. Write down what the machine is
lscpu; free -h; df -h /; sudo dmidecode -t memory
```

In the `clinfo` output, note the number of compute units, max clock, local memory size, sub-group sizes, and whether these extensions appear: `cl_khr_fp16` (fp16 maths), `cl_intel_subgroups` (sub-group tricks) and `cl_khr_integer_dot_product` (DP4A). Later chapters rely on all three.

**Done when:** `clinfo` lists the Iris Xe.
**If it doesn't (gate G1):** check the render group, kernel version and driver package; as a last resort use `pocl` (OpenCL on the CPU) so you can keep learning.

![Phase 1, first half: get the machine ready](diagrams/03-phase1-setup.drawio.svg)

## Review questions

- What's the difference between a sub-group and a work-group?
- Why does sharing RAM with the CPU help in one way and hurt in another?
