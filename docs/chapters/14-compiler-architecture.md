# Chapter 14: Compiler architecture: DSL, IR and lowering

**Prerequisites:** chapters 4 (OpenCL, JIT), 7 (program instance), 8 (Triton), 10 (hand-written kernels).
**Blueprint coverage:** section 3 (module contracts), section 7 (language surface, IR ops), phase 6.

You've now written the same kernels in Triton and by hand in OpenCL. The OpenCL versions are long and tied to Iris Xe. Your compiler's job: let you write the short, Triton-like version, and **produce** the OpenCL for you.

## Compiler pipeline

![What your compiler does with one decorated Python function](diagrams/14-compiler-pipeline.drawio.svg)

## The DSL

A **DSL** (domain-specific language) is a small language for one job. TileXe's is ordinary-looking Python with a decorator:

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

Read it with chapter 7 in mind: one program instance, one output tile, slide along K. No work-item ids, no masks (`tile_load` checks bounds for you), no barriers.

The rules: tile sizes are `Const` powers of two fixed at compile time; memory is touched only through `tile_load` and `tile_store`; unsupported Python (recursion, exceptions) gives a clear error pointing at the line.

## Parsing Python into an AST

Python can hand you a function's own source as a tree: "a `for` loop, whose body has an assignment, whose right side is a call to `tile_dot`…". That tree is the **AST** (abstract syntax tree). Python's `inspect` and `ast` modules give it to you for free. Your decorator walks that tree and builds the IR.

## The tile IR

An **IR** (intermediate representation) is how the compiler holds the program internally: a simple, regular list of operations that's easy to inspect and rewrite. TileXe's IR operations are exactly the tile words: `program_id`, `tile_load`, `tile_store`, `tile_dot`, `tile_reduce`, `tile_map` (elementwise maths), `tile_broadcast`, `tile_cast`, constants and counted loops.

Every value in the IR is a **tile** with a type:

- **shape** and **dtype** (e.g. 64×16, fp16),
- **memory space**: global, SLM or registers,
- later, a **layout**: which work-item holds which elements (chapter 15).

The IR uses **SSA** form: each value is assigned once and never changed. `acc = tile_dot(a, b, acc)` becomes a new value each loop step. This makes it easy for passes to see where every value came from.

![Every IR value is a tile with a type, assigned once (SSA)](diagrams/14-ir-tile-value.drawio.svg)

## Verifier and printer

- The **verifier** checks the IR makes sense: shapes line up for `tile_dot`, dtypes match, constants are constant.
- The **printer** writes the IR as readable text. You'll compare this text to saved **golden files** in tests: a golden file is a copy of the output you checked by hand and decided is right. Any change in what the compiler produces then shows up immediately as a test failure.

## Lowering to OpenCL C

**Lowering** means translating a high-level op into lower-level ones. The first version should be the simplest that works: **naive lowering**, one work-item per output element, like matmul v0. Slow but correct. Speed comes in chapter 15.

Here is vector add at all three levels. The IR format is yours to design; this is one reasonable way to print it.

![One kernel at three levels: DSL, tile IR, naive OpenCL C (vector add, BLOCK = 1024)](diagrams/14-lowering-example.drawio.svg)

## The runtime

Wrap what you did by hand in chapter 4 into small classes: `Device`, `Buffer` (with a pool, so buffers are reused, not reallocated), `Kernel` with a `launch`, and profiling through events.

## Build: phase 6

1. Runtime classes.
2. IR types and ops; verifier; printer.
3. The `@tilexe.kernel` decorator: AST → IR, with tile sizes as compile-time constants.
4. Naive lowering to OpenCL C.

**Done when (phase 6 gate):** vector add, softmax and matmul compile end to end, run correctly, and their IR prints.

## Review questions

- What does the DSL hide that your chapter 10 kernels had to spell out?
- Why build a separate IR instead of going straight from AST to OpenCL text?
