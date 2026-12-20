# Chapter 4: OpenCL programming

*You need: chapter 3. Blueprint: sections 3 and 4, phase 1.*

Your program starts on the CPU; the workers live on the GPU. **OpenCL**, a standard way to talk to GPUs from many makers, carries the work across. You'll drive it from Python with a library called **pyopencl**.

## Host and device

The CPU side, your Python program, is the **host**. The GPU is the **device**. The host prepares data, sends the kernel, says "go", waits, and collects the result.

![The host (Python on the CPU) hands work to the device (GPU)](diagrams/04-host-and-device.drawio.svg)

| Piece | What it is |
| --- | --- |
| Device | the GPU you picked |
| Context | your session with that device |
| Buffer | a block of memory a kernel can read or write |
| Program | kernel source code, compiled by the driver |
| Command queue | the line of jobs you've sent, run in order |
| Event | a receipt for one job, stamped with its start and end times |

Kernels are written in **OpenCL C**, a small dialect of C. The driver compiles them while your program runs, the first time each is used. That's **JIT** (just-in-time) compilation, and it's what makes TileXe possible: a program can write kernel source as text and run it a moment later.

## Your first kernel

```c
__kernel void add(__global const float* a,
                  __global const float* b,
                  __global float* c) {
    int i = get_global_id(0);   // "which work-item am I?"
    c[i] = a[i] + b[i];
}
```

`__kernel` marks a function the host can launch. `__global` means the pointer leads to main memory. `get_global_id(0)` gives each work-item its own number.

You launch it with a **global size** (total work-items, say 1,048,576) and a **local size** (work-items per work-group, say 256). Together they're the **launch grid**. This kernel doesn't check bounds, so the global size must equal the array length and be a multiple of the local size.

![Vector add: work-item i computes c(i) = a(i) + b(i)](diagrams/04-vector-add.drawio.svg)

## The host program

```python
import numpy as np
import pyopencl as cl

SOURCE = open("add.cl").read()              # the kernel above, saved in a file

ctx = cl.create_some_context(interactive=False)          # pick the GPU
queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)

n = 1 << 20                                  # 1,048,576 numbers
rng = np.random.default_rng(0)               # seeded, so every run is the same
a = rng.random(n, dtype=np.float32)
b = rng.random(n, dtype=np.float32)
c = np.empty_like(a)

mf = cl.mem_flags
a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)   # copy a to the GPU side
b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, c.nbytes)

program = cl.Program(ctx, SOURCE).build()    # JIT: the driver compiles it now
event = program.add(queue, (n,), (256,), a_buf, b_buf, c_buf)   # global size, local size, arguments
event.wait()
cl.enqueue_copy(queue, c, c_buf)             # copy the result back

assert np.array_equal(c, a + b)              # check against NumPy
print("kernel time:", (event.profile.end - event.profile.start) / 1e6, "ms")
```

**Time on the device's clock.** A stopwatch on the host also counts Python and queueing. With profiling on, each event records when the GPU started and finished the kernel; `end − start` is the true kernel time. Every speed number in TileXe comes from it.

**Check every answer.** Compute the same thing on the CPU with **NumPy** (Python's standard array library) and compare. Vector add must match exactly. Harder kernels get a small allowed difference, a **tolerance**, because the GPU adds numbers in a different order.

## The runtime

Every kernel from now on is launched the same way, so wrap the steps above into a few small classes: `Device`, `Buffer` (pooled, so buffers are reused), `Kernel` with a `launch`, and profiling through events. Also save each compiled kernel to disk, keyed by its source, build options, device name and driver version, so it's never compiled twice. This is the **runtime**. Hand-written kernels, the engine and the compiler's kernels all go through it.

Why OpenCL and not Intel's SYCL or Level Zero? Its runtime is a small package, it exposes everything needed here (sub-groups, shared local memory, fast block reads), and the alternatives need a multi-gigabyte toolkit or matrix hardware Iris Xe lacks.

## Build: device probe (phase 1, part 2)

1. Write `bench/probe.py`: through pyopencl, record the device name, compute units, clock, global and local memory, maximum work-group size, sub-group sizes and extensions, plus the CPU model, RAM size and type, kernel and driver versions.
2. Run the vector add with profiling, check it against NumPy, print the kernel time.
3. Wrap it into the runtime (`tilexe/runtime/`) with the disk cache, and run it again through that.
4. Confirm Triton's CPU mode starts: `TRITON_INTERPRET=1` with a tiny vector add (Triton itself comes in chapter 8).
5. Save everything to `results/<run>/system_info.json`.
6. Start `tilexe/cli.py` with a `doctor` command that runs the probe and explains how to fix anything missing. Later phases add `bench`, `compile`, `convert` and `chat`.

**Done when (phase 1 gate):** the device is listed, vector add is correct, and events give a time.

![Phase 1, second half: prove the GPU works and record the machine](diagrams/04-phase1-build.drawio.svg)

## Before you go on

- Why time a kernel with device events rather than a host stopwatch?
- What does JIT compilation make possible?
