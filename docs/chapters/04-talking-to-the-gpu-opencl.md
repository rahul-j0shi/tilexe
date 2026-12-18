# Chapter 4: Talking to the GPU with OpenCL

**You need:** chapter 3 (kernel, work-item, work-group).
**Serves blueprint:** section 3 (design decisions), section 4 (repo, conventions), phase 1.

Chapter 3 said a kernel runs on many work-items. But your program starts on the CPU. How does it hand work to the GPU? Through **OpenCL**.

## Host and device

- The **host** is the CPU side: your Python program.
- The **device** is the GPU.

The host's job: prepare data, send the kernel, say "go", wait, read the result.

![The host (Python on the CPU) hands work to the device (GPU)](diagrams/04-host-and-device.drawio.svg)

## OpenCL in six pieces

OpenCL is a standard way to talk to GPUs from many vendors. You'll use it from Python through **pyopencl**.

| Piece | What it is | Picture |
| --- | --- | --- |
| Device | The GPU you picked | the kitchen |
| Context | Your session with that device | your booking at the kitchen |
| Buffer | A block of memory the kernel can read or write | a tray of ingredients |
| Program | Kernel source code, compiled by the driver | the recipe, translated for this kitchen |
| Command queue | The line of jobs you've sent | order tickets on a rail |
| Event | A receipt for one job, with start and end times | the timestamp on each ticket |

Kernels are written in **OpenCL C**, a small C dialect. The driver compiles it **while your program runs**, the first time you use it. Compiling at the last moment is called **JIT** (just-in-time). This is why TileXe can generate code and run it straight away.

## A first kernel: vector add

```c
__kernel void add(__global const float* a,
                  __global const float* b,
                  __global float* c) {
    int i = get_global_id(0);   // "which work-item am I?"
    c[i] = a[i] + b[i];
}
```

- `__kernel` marks a function the host can launch.
- `__global` means "this pointer is in main memory".
- `get_global_id(0)` gives each work-item its own number.

The host launches it with a **global size** (total work-items, e.g. 1,000,000) and a **local size** (work-items per work-group, e.g. 256). Together these are the launch grid.

![Vector add: work-item i computes c(i) = a(i) + b(i)](diagrams/04-vector-add.drawio.svg)

## Profiling: timing on the GPU itself

Timing with a stopwatch on the host includes waiting, Python overhead and queueing. Instead, turn on profiling on the queue; each event then records exactly when the GPU **started and finished** the kernel. `end − start` is the true kernel time. Every speed number in TileXe comes from this.

## Checking the answer

Never trust a GPU result you haven't checked. Compute the same thing with NumPy (or PyTorch) on the CPU and compare. For vector add they should match exactly. For harder kernels you'll allow a tiny difference (a **tolerance**, chapter 21).

## Why OpenCL and not something else?

Intel also offers SYCL and Level Zero. The blueprint picks OpenCL because the runtime is a small package, it exposes everything you need (sub-groups, shared local memory, Intel's fast block reads), and the alternatives either need a multi-gigabyte toolkit or rely on matrix hardware Iris Xe doesn't have.

## Good habits from day one

- **One repo**, laid out as in blueprint section 4. Create only the folders you need as you go.
- **Commit after each working step**, and tag the end of each phase (`phase-1-done`).
- **Seeded random inputs**, so a run gives the same numbers every time.
- **Write down surprises** in `docs/lessons.md` after each phase. It becomes your write-up later.

## Build: phase 1, second half

1. Write `bench/probe.py`: use pyopencl to read the device name, compute units, clock, global and local memory, max work-group size, sub-group sizes and extensions. Add CPU model, RAM size and type, kernel and driver versions.
2. Run the vector-add kernel above with profiling on. Compare against NumPy. Print the kernel time from the event.
3. Check Triton's interpreter works on the laptop: `TRITON_INTERPRET=1` with a tiny vector add (you'll learn Triton in chapter 8; for now just confirm it runs).
4. Save everything to `results/<run>/system_info.json`.

**Done when (phase 1 gate):** device listed, vector add correct, profiling events give a time.

![Phase 1, second half: prove the GPU works and record the machine](diagrams/04-phase1-build.drawio.svg)

## Check yourself

- Why is the kernel compiled at run time rather than ahead of time?
- Why use event timestamps instead of timing on the host?
