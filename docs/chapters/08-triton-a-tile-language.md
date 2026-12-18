# Chapter 8: Triton, a tile language someone else built

**You need:** chapter 7 (tiles, program instance, masks).
**Serves blueprint:** section 3 (Triton kept separate), section 4 (interpreter), phase 3.

Chapter 7 described the tile way of thinking. **Triton** is a well-known Python language built on exactly that idea. Learning it first shows you what your own compiler should feel like to use.

## Where Triton fits in TileXe

- Triton can't run on Iris Xe (Intel's Triton backend doesn't support it).
- So you use Triton in two places only: its **interpreter** on the laptop (runs kernels slowly on the CPU, good for checking answers), and a real **NVIDIA T4** later (chapter 20).
- TileXe does not generate Triton. The Triton kernels are an independent reference.

![Two ways to describe the same work](diagrams/08-opencl-vs-triton-view.drawio.svg)

## The handful of Triton words

| Triton | Meaning | Chapter 7 idea |
| --- | --- | --- |
| `@triton.jit` | "this function is a kernel" | |
| `tl.program_id(0)` | which tile am I? | program id |
| `tl.arange(0, BLOCK)` | the numbers 0…BLOCK-1, as a tile | indices inside the tile |
| `tl.load(ptr, mask=...)` | fetch a tile, skipping out-of-range spots | load + mask |
| `tl.store(ptr, x, mask=...)` | write a tile | store + mask |
| `tl.dot(a, b)` | multiply two tiles | tiled matmul's inner step |
| `tl.constexpr` | a value fixed at compile time, like a tile size | |
| `@triton.autotune` | try several tile sizes, keep the fastest | |

## Vector add in Triton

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

Compare with chapter 4's OpenCL version: there's no "which work-item am I". You only say what one block does. Triton decides how the work-items inside split it.

The **launch grid** is the number of program instances: for n = 10,000 and BLOCK = 1024, the grid is 10 (the last one is partly masked).

![n = 10,000 and BLOCK = 1024 gives a grid of 10 programs](diagrams/08-launch-grid.drawio.svg)

## The interpreter

Set `TRITON_INTERPRET=1` and Triton runs the kernel in plain Python on the CPU. It's slow, so keep test shapes small, but it lets you check correctness with no GPU at all.

## Testing every kernel

Each kernel gets a PyTorch fp32 reference and three test shapes:

- **aligned:** sizes that are exact multiples of the block size,
- **non-aligned:** sizes that aren't (tests the masks),
- **size 1:** the smallest edge case.

## Build: phase 3

Study the words in the table, then write these kernels in `triton_ref/`, in this order (each one builds on the last):

1. vector add
2. row sum (a reduction)
3. row softmax
4. RMSNorm
5. tiled matmul with `BLOCK_M`, `BLOCK_N`, `BLOCK_K`
6. RoPE
7. decode attention
8. SwiGLU

Write 1, 2 and 5 now; they need only chapters 7 and 8. Kernels 3, 4, 6, 7 and 8 are pieces of the language model, so write them after chapter 12 explains what they compute. Chapter 13 reminds you. Nothing else waits on this phase, so splitting it is fine.

Write a paragraph in `docs/lessons.md` on how the launch grid maps to blocks of work.

**Done when (phase 3 gate):** all kernels pass their tests in the interpreter.

![Phase 3: Triton reference kernels, in two rounds](diagrams/08-phase3-order.drawio.svg)

## Check yourself

- What does Triton hide from you that OpenCL makes you write?
- Why is the mask needed even when you choose the block size yourself?
