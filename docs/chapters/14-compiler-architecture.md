# Chapter 14: Compiler architecture: DSL, IR and lowering

*You need: chapters 4, 7, 8 and 10. Blueprint: sections 3 and 7, phase 6.*

You've written the same kernels in Triton and by hand in OpenCL. The OpenCL versions are long and bound to Iris Xe. Your compiler's job is to let you write the short, Triton-like version and **produce** the OpenCL for you.

![What your compiler does with one decorated Python function](diagrams/14-compiler-pipeline.drawio.svg)

## The language you'll write in

A **DSL** (domain-specific language) is a small language for one job. TileXe's looks like ordinary Python with a decorator:

```python
@tilexe.kernel
def matmul(A: Tensor[f16], B: Tensor[f16], C: Tensor[f16],
           BM: Const, BN: Const, BK: Const):
    pm, pn = program_id(0), program_id(1)
    acc = tile_zeros((BM, BN), f32)
    for k in range(0, A.shape[1], BK):
        a = tile_load(A, (pm * BM, k), (BM, BK))
        b = tile_load(B, (k, pn * BN), (BK, BN))
        acc = tile_dot(a, b, acc)
    tile_store(C, (pm * BM, pn * BN), tile_cast(acc, f16))
```

Read it with chapter 7 in mind: one program instance, one output tile, sliding along K. There are no work-item ids, no masks (`tile_load` checks bounds for you) and no barriers.

The rules: tile sizes are `Const` powers of two, fixed at compile time; memory is touched only through `tile_load` and `tile_store`; and unsupported Python (recursion, exceptions) gives a clear error that points at the line.

## From Python to a tree

Python can hand you a function's own source as a tree: "a `for` loop, whose body holds an assignment, whose right side calls `tile_dot`…". That tree is the **AST** (abstract syntax tree), and Python's `inspect` and `ast` modules give it to you for free. Your decorator walks it and builds the IR.

## The IR

An **IR** (intermediate representation) is how the compiler holds a program inside itself: a plain, regular list of operations that's easy to inspect and rewrite. TileXe's operations are the tile words: `program_id`, `tile_load`, `tile_store`, `tile_dot`, `tile_reduce`, `tile_map` (elementwise maths), `tile_broadcast` (stretching a smaller tile to a bigger shape), `tile_cast`, constants and counted loops.

Every value in the IR is a tile with a type:

- a **shape** and **dtype** (say, 64 × 16 in fp16);
- a **memory space**: global, SLM or registers;
- later, a **layout**: which work-item holds which elements (chapter 15).

Values follow **SSA** (static single assignment): each is assigned once and never changed. `acc = tile_dot(a, b, acc)` makes a new value on every loop step. That way a pass can always see exactly where a value came from.

![Every IR value is a tile with a type, assigned once (SSA)](diagrams/14-ir-tile-value.drawio.svg)

## Checking and printing

The **verifier** checks the IR makes sense: shapes line up for `tile_dot`, dtypes match, constants are constant. The **printer** writes it as readable text, which tests compare against **golden files**: saved outputs you checked by hand and declared correct. Any change in what the compiler produces then fails a test at once.

## Lowering

**Lowering** translates high-level operations into lower-level ones, ending in OpenCL C. Start with the simplest version that works: **naive lowering**, one work-item per output, like matmul v0. Slow, but correct. Speed is chapter 15's job.

Here is vector add at all three levels. The IR's text format is yours to design; this is one reasonable choice.

![One kernel at three levels: DSL, tile IR, naive OpenCL C (vector add, BLOCK = 1024)](diagrams/14-lowering-example.drawio.svg)

## Build: phase 6

1. IR types and operations, the verifier and the printer.
2. The `@tilexe.kernel` decorator: AST → IR, with tile sizes as compile-time constants.
3. Naive lowering to OpenCL C, built and launched through chapter 4's runtime.

**Done when (phase 6 gate):** vector add, softmax and matmul compile end to end, run correctly, and print their IR.

## Before you go on

- What does the DSL hide that your chapter 10 kernels had to spell out?
- Why build an IR instead of going straight from the AST to OpenCL text?
