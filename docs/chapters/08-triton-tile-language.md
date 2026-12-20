# Chapter 8: Triton: a tile-level language

*You need: chapter 7. Blueprint: sections 3 and 4, phase 3.*

**Triton** is a popular Python language built on chapter 7's idea: you write what one tile's worth of work does. Learning it first shows you what your own compiler should feel like to use.

## Triton's role here

Triton can't run on Iris Xe; Intel's Triton support doesn't include it. So you'll use its **interpreter**, a mode that runs kernels slowly in plain Python on the CPU. That's all you need to check answers. TileXe never generates Triton: these kernels are an independent answer key.

![Two ways to describe the same work](diagrams/08-opencl-vs-triton-view.drawio.svg)

## The words of Triton

| Triton | Meaning | Chapter 7 idea |
| --- | --- | --- |
| `@triton.jit` | this function is a kernel | the kernel |
| `tl.program_id(0)` | which tile am I? | program id |
| `tl.arange(0, BLOCK)` | the numbers 0 … BLOCK−1, as a tile | positions inside the tile |
| `tl.load(ptr, mask=...)` | fetch a tile, skipping out-of-range spots | load and mask |
| `tl.store(ptr, x, mask=...)` | write a tile | store and mask |
| `tl.dot(a, b)` | multiply two tiles | the tiled matmul's inner step |
| `tl.constexpr` | a value fixed when compiling, like a tile size | BM, BN, BK |
| `@triton.autotune` | try several tile sizes, keep the fastest | choosing tile sizes |

## Vector add in Triton

```python
@triton.jit
def add(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                 # which block of BLOCK numbers am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                        # don't run off the end
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)
```

`a_ptr` is where array `a` starts in memory, so `a_ptr + offs` is a whole tile of addresses and `tl.load` fetches them all at once. Compare chapter 4's OpenCL version: there is no "which work-item am I". You describe one block; Triton splits it among work-items.

To launch it, run Python with `TRITON_INTERPRET=1` set (for example `TRITON_INTERPRET=1 python test_add.py`), since there's no GPU Triton can use:

```python
import torch, triton
n = 10_000
a, b = torch.rand(n), torch.rand(n)
c = torch.empty(n)
grid = (triton.cdiv(n, 1024),)             # 10,000 / 1024, rounded up = 10 programs
add[grid](a, b, c, n, BLOCK=1024)
assert torch.allclose(c, a + b)
```

The **launch grid** here is the number of program instances: 10, with the last one partly masked.

![n = 10,000 and BLOCK = 1024 gives a grid of 10 programs](diagrams/08-launch-grid.drawio.svg)

## Testing a kernel

Each kernel is compared with a PyTorch fp32 version on three shapes:

- **aligned**, sizes that are exact multiples of the block size;
- **non-aligned**, sizes that aren't, which exercise the masks;
- **size 1**, the smallest edge case.

## Build: phase 3, part 1

Phase 3 is eight Triton kernels in `triton_ref/`. Write the three that need only chapters 7 and 8, in this order:

1. vector add
2. row sum (a reduction)
3. tiled matmul, with `BLOCK_M`, `BLOCK_N`, `BLOCK_K`

Test each in the interpreter on the three shapes, then write a paragraph in `docs/lessons.md` on how the launch grid maps to blocks of work.

The other five (softmax, RMSNorm, RoPE, decode attention, SwiGLU) are pieces of the language model. You'll write them in chapter 13, once chapter 12 has explained them. Nothing waits on this phase, so splitting it is fine.

![Phase 3: Triton reference kernels, in two rounds](diagrams/08-phase3-order.drawio.svg)

## Before you go on

- What does Triton hide that OpenCL makes you write?
- Why is the mask needed even when you choose the block size yourself?
