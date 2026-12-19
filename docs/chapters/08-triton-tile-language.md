# Chapter 8: Triton: a tile-level language

**Prerequisites:** chapter 7 (tiles, program instance, masks).
**Blueprint coverage:** section 3 (Triton kept separate), section 4 (interpreter), phase 3.

Chapter 7 described the tile way of thinking. **Triton** is a well-known Python language built on exactly that idea. Learning it first shows you what your own compiler should feel like to use.

## Triton's role in TileXe

- Triton can't run on Iris Xe (Intel's Triton backend doesn't support it).
- So you use Triton in two places only: its **interpreter** on the laptop (runs kernels slowly on the CPU, good for checking answers), and a real **NVIDIA T4** later (chapter 20).
- TileXe does not generate Triton. The Triton kernels are an independent reference.

![Two ways to describe the same work](diagrams/08-opencl-vs-triton-view.drawio.svg)

## Core Triton operations

| Triton | Meaning | Chapter 7 idea |
| --- | --- | --- |
| `@triton.jit` | "this function is a kernel" | the kernel |
| `tl.program_id(0)` | which tile am I? | program id |
| `tl.arange(0, BLOCK)` | the numbers 0…BLOCK-1, as a tile | indices inside the tile |
| `tl.load(ptr, mask=...)` | fetch a tile, skipping out-of-range spots | load + mask |
| `tl.store(ptr, x, mask=...)` | write a tile | store + mask |
| `tl.dot(a, b)` | multiply two tiles | tiled matmul's inner step |
| `tl.constexpr` | a value fixed at compile time, like a tile size | BM, BN, BK |
| `@triton.autotune` | try several tile sizes, keep the fastest | choosing tile sizes |

## Vector addition in Triton

```python
@triton.jit
def add(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                 # which block of 1024 am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                        # don't run off the end
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)
```

`a_ptr` is where array `a` starts in memory, so `a_ptr + offs` is a whole tile of addresses at once, and `tl.load` fetches all of them.

Compare with chapter 4's OpenCL version: there's no "which work-item am I". You only say what one block does. Triton decides how the work-items inside split it.

Launching it from Python, with PyTorch tensors as the arrays:

```python
import torch, triton
n = 10_000
a, b = torch.rand(n), torch.rand(n)
c = torch.empty(n)
grid = (triton.cdiv(n, 1024),)             # how many programs: 10,000 / 1024, rounded up = 10
add[grid](a, b, c, n, BLOCK=1024)
assert torch.allclose(c, a + b)
```

The **launch grid** is the number of program instances: for n = 10,000 and BLOCK = 1024, the grid is 10 (the last one is partly masked).

![n = 10,000 and BLOCK = 1024 gives a grid of 10 programs](diagrams/08-launch-grid.drawio.svg)

## The Triton interpreter

Set the environment variable `TRITON_INTERPRET=1` (for example `TRITON_INTERPRET=1 python test_add.py`) and Triton runs the kernel in plain Python on the CPU. It's slow, so keep test shapes small, but it lets you check correctness with no GPU at all.

## Kernel testing

Each kernel gets a PyTorch fp32 reference and three test shapes:

- **aligned:** sizes that are exact multiples of the block size,
- **non-aligned:** sizes that aren't (tests the masks),
- **size 1:** the smallest edge case.

## Build: phase 3, part 1

Phase 3 is eight Triton reference kernels in `triton_ref/`. Write the three that need only chapters 7 and 8 now, in this order:

1. vector add
2. row sum (a reduction)
3. tiled matmul with `BLOCK_M`, `BLOCK_N`, `BLOCK_K`

Test each in the interpreter against PyTorch, on the three shapes above. Then write a paragraph in `docs/lessons.md` on how the launch grid maps to blocks of work.

The other five (softmax, RMSNorm, RoPE, decode attention and SwiGLU) are pieces of the language model. You'll write them in chapter 13, once chapter 12 has explained what they compute. Nothing else waits on this phase, so splitting it is fine.

![Phase 3: Triton reference kernels, in two rounds](diagrams/08-phase3-order.drawio.svg)

## Review questions

- What does Triton hide from you that OpenCL makes you write?
- Why is the mask needed even when you choose the block size yourself?
