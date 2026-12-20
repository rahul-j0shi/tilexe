# Chapter 4: OpenCL programming

**Prerequisites:** chapter 3 (kernel, work-item, work-group).
**Blueprint coverage:** section 3 (design decisions), section 4 (repo, conventions), phase 1.

Chapter 3 said a kernel runs on many work-items. But your program starts on the CPU. How does it hand work to the GPU? Through **OpenCL**.

## Host and device

- The **host** is the CPU side: your Python program.
- The **device** is the GPU.

The host's job: prepare data, send the kernel, say "go", wait, read the result.

![The host (Python on the CPU) hands work to the device (GPU)](diagrams/04-host-and-device.drawio.svg)

## Core OpenCL objects

OpenCL is a standard way to talk to GPUs from many vendors. You'll use it from Python through **pyopencl**.

| Piece | What it is |
| --- | --- |
| Device | The GPU you picked |
| Context | Your session with that device |
| Buffer | A block of memory the kernel can read or write |
| Program | Kernel source code, compiled by the driver |
| Command queue | The line of jobs you've sent, run in order |
| Event | A receipt for one job, with its start and end times |

Kernels are written in **OpenCL C**, a small C dialect. The driver compiles it **while your program runs**, the first time you use it. Compiling at the last moment is called **JIT** (just-in-time). This is why TileXe can generate code and run it straight away.

## First kernel: vector addition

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

The host launches it with a **global size** (total work-items, e.g. 1,048,576) and a **local size** (work-items per work-group, e.g. 256). Together these are the **launch grid**. Keep the global size a multiple of the local size; this kernel has no bounds check, so it also has to equal the array length.

![Vector add: work-item i computes c(i) = a(i) + b(i)](diagrams/04-vector-add.drawio.svg)

## The host program

This is the whole host side in Python, with pyopencl. Each line is one of the objects in the table above.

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

## Profiling with device events

Timing with a stopwatch on the host includes waiting, Python overhead and queueing. Instead, turn on profiling on the queue; each event then records exactly when the GPU **started and finished** the kernel. `end − start` is the true kernel time. Every speed number in TileXe comes from this.

## Validating results

Never trust a GPU result you haven't checked. Compute the same thing with NumPy (Python's standard array library) or PyTorch on the CPU and compare, as the last lines of the host program do. For vector add they should match exactly. For harder kernels you'll allow a tiny difference (a **tolerance**, chapter 20).

## The runtime

Every kernel from here on is launched the same way, so wrap the steps above into a few small classes: `Device`, `Buffer` (with a pool, so buffers are reused, not reallocated), `Kernel` with a `launch`, and profiling through events. Add one more thing: save each compiled kernel on disk, keyed by a hash of its source, the build options, the device name and the driver version, so the next run doesn't compile it again. Your hand-written kernels, the engine and, later, the compiler's kernels all go through this one runtime.

## Why OpenCL

Intel also offers SYCL and Level Zero. The blueprint picks OpenCL because the runtime is a small package, it exposes everything you need (sub-groups, shared local memory, Intel's fast block reads), and the alternatives either need a multi-gigabyte toolkit or rely on matrix hardware Iris Xe doesn't have.

## Build: device probe (phase 1, part 2)

1. Write `bench/probe.py`: use pyopencl to read the device name, compute units, clock, global and local memory, max work-group size, sub-group sizes and extensions. Add CPU model, RAM size and type, kernel and driver versions.
2. Run the vector-add kernel above with profiling on. Compare against NumPy. Print the kernel time from the event.
3. Wrap it into the runtime classes above (`tilexe/runtime/`), with the on-disk cache, and run the vector add again through them.
4. Check Triton's interpreter works on the laptop: `TRITON_INTERPRET=1` with a tiny vector add (you'll learn Triton in chapter 8; for now just confirm it runs).
5. Save everything to `results/<run>/system_info.json`.
6. Start `tilexe/cli.py` with a `doctor` command that runs this probe and prints how to fix anything missing (no GPU found, not in the `render` group, an extension missing). Later phases add `bench`, `compile`, `convert` and `chat` to the same command.

**Done when (phase 1 gate):** device listed, vector add correct, profiling events give a time.

![Phase 1, second half: prove the GPU works and record the machine](diagrams/04-phase1-build.drawio.svg)

## Review questions

- Why is the kernel compiled at run time rather than ahead of time?
- Why use event timestamps instead of timing on the host?
