# Chapter 3: GPU architecture and the execution model

*You need: chapters 1 and 2. Blueprint: sections 2 and 13, phase 1 (setup).*

A matmul, chapter 2 showed, is millions of multiply-adds, and none of them needs to wait for another. Work like that can all happen at once, if you have enough hands. A GPU is enough hands.

## Two chips sharing one memory

| | CPU: i7-1355U | GPU: Iris Xe |
| --- | --- | --- |
| Workers | 10 cores, 12 threads | 96 **EUs** (execution units), each working on several numbers at once |
| Style | each core does its own thing | many lanes do the same instruction together |
| Memory | system RAM | **the same** system RAM |

![A few clever workers versus many simple ones](diagrams/03-cpu-vs-gpu.drawio.svg)

Iris Xe is an **integrated** GPU: it lives on the same chip as the CPU and has no memory of its own. That is a blessing, since nothing has to be copied between them, and a constraint, since both compete for the same supply of data.

## A kernel, run a million times

A **kernel** is written once and run many times in parallel, each copy on its own piece of data. To add two vectors of a million numbers, the kernel says only: "I am worker number `i`; I compute `c[i] = a[i] + b[i]`." Launch a million workers and the job is done.

## How the workers are organised

GPUs arrange their workers in three nested levels, and every chapter after this one speaks in their terms. (NVIDIA's CUDA uses different names for the same ideas, shown in brackets, because you'll meet them in other writing.)

1. A **work-item** is one worker running one copy of the kernel. (*thread*)
2. A **sub-group** is 8, 16 or 32 work-items that move **in lockstep**, executing the same instruction at the same moment, like rowers in one boat. Because they move together, they can pass values to each other almost for free. (*warp*)
3. A **work-group** is a larger team of several sub-groups. Its members share a small, fast scratch memory, and they can stop at a **barrier**, a point where everyone waits until the whole team has arrived. (*block*)

A whole launch is a grid of work-groups.

![How GPU workers are organised (CUDA names in brackets)](diagrams/03-worker-hierarchy.drawio.svg)

Lockstep has a price. If half a sub-group takes an `if` branch and half doesn't, the sub-group runs both paths one after the other, with half its rowers resting each time. Keep neighbouring work-items doing the same thing.

## The circuit Iris Xe doesn't have

Many bigger GPUs carry special circuits that multiply a whole small block of numbers in a single instruction; NVIDIA calls them **Tensor Cores**. Iris Xe has none. On this laptop a matmul is nothing but ordinary multiply-adds, and making them fast is chapter 10's craft. The closest thing Iris Xe offers is **DP4A**: one instruction that multiplies four pairs of small whole numbers (int8) and adds up the results.

## Build: environment setup (phase 1, part 1)

These are the commands from blueprint section 4, with what each one does.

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

In the `clinfo` output, note the number of compute units, the maximum clock, the local memory size, the sub-group sizes, and whether three **extensions** (optional features a driver can offer) are present: `cl_khr_fp16` for fp16 maths, `cl_intel_subgroups` for sub-group tricks, and `cl_khr_integer_dot_product` for DP4A. Later chapters rely on all three.

**Done when:** `clinfo` lists the Iris Xe.
**If it doesn't (gate G1):** a **gate** is a check that can change the plan. Check the `render` group, the kernel version and the driver package; as a last resort, install `pocl`, which runs OpenCL on the CPU, so you can keep learning while you fix the GPU.

![Phase 1, first half: get the machine ready](diagrams/03-phase1-setup.drawio.svg)

## Before you go on

- What's the difference between a sub-group and a work-group?
- Why does sharing RAM with the CPU help in one way and hurt in another?
