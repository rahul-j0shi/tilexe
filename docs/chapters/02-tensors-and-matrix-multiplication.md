# Chapter 2: Tensors and matrix multiplication

**Prerequisites:** chapter 1.
**Blueprint coverage:** sections 2, 6 (model shapes), 9 (GFLOPS).

Chapter 1 said a model is a big pile of numbers and running it is mostly multiply-add. This chapter makes that concrete. The maths is school-level: multiplying and adding, organised in tables.

## Tensors

- One number: a **scalar**. `3.5`
- A row of numbers: a **vector**. `[1, 2, 3]` has 3 elements.
- A table: a **matrix**. 2 rows × 3 columns is written as shape `[2, 3]`.
- Any number of dimensions: a **tensor**. "Tensor" is just the general word.

The **shape** says how big each dimension is. In Qwen3-0.6B, the Q projection weight (chapter 12) turns 1,024 inputs into 2,048 outputs, so it is a matrix of 1,024 × 2,048: about 2 million numbers.

## Memory layout

Memory is one long line of slots. A `[2, 3]` matrix is stored row by row (**row-major**):

![A matrix is stored row by row in one long line of memory](diagrams/02-row-major-memory.drawio.svg)

To find row `r`, column `c`: slot `r × 3 + c`. The `3` (how far you jump to get to the next row) is called the **stride**. This matters later: reading neighbouring slots is fast, jumping around is slow.

## Matrix multiplication

`C = A × B`, where A is `[M, K]` and B is `[K, N]`, gives C of shape `[M, N]`.

Each output `C[i][j]` = take row `i` of A, take column `j` of B, multiply them element by element, add it all up.

```text
A = [1 2 3]     B = [1 0]      C[0][0] = 1·1 + 2·2 + 3·0 = 5
    [4 5 6]         [2 1]      C[0][1] = 1·0 + 2·1 + 3·1 = 5
                    [0 1]      C[1][0] = 4·1 + 5·2 + 6·0 = 14
                               C[1][1] = 4·0 + 5·1 + 6·1 = 11
```

Every output is K multiply-adds. There are M × N outputs. So a matmul is **M × N × K multiply-adds**.

![Matmul: each output is one row of A times one column of B, added up](diagrams/02-matmul.drawio.svg)

## Counting work in FLOPs

A **FLOP** is one floating-point operation: one multiply, or one add. A multiply-add is 2 FLOPs.

So a matmul costs **2 × M × N × K FLOPs**. For M = N = K = 1024 that's about 2.1 billion FLOPs.

**GFLOPS** = billions of FLOPs per second. If that matmul takes 2 ms, you achieved about 1,070 GFLOPS. This is how you'll grade every matmul kernel.

## Matrix-vector multiplication (GEMV)

When M = 1, A is a single row (a vector) and the matmul becomes **vector × matrix**, called **GEMV** (short for "general matrix-vector multiply"). In the model this happens when you generate one new word at a time. It looks like a tiny matmul, but chapter 6 shows it behaves completely differently, because each weight is used only once.

![GEMV: when M = 1, the matmul becomes a vector times a matrix](diagrams/02-gemv.drawio.svg)

## Data types

Each number takes some bytes. The format is the **dtype**:

| dtype | bytes | what it's like |
| --- | --- | --- |
| fp32 | 4 | a normal floating-point number (one with a decimal point), ~7 significant digits |
| fp16 | 2 | half the size, ~3 digits, max value 65,504 |
| bf16 | 2 | same size as fp16, fewer digits, but the same huge range as fp32 |
| int8 | 1 | whole numbers from -128 to 127 |

Smaller formats mean fewer bytes to move and store, at the cost of accuracy. Chapter 9 is all about this trade.

![One number, four sizes: each box is one byte](diagrams/02-dtypes.drawio.svg)

## Relevance to TileXe

Almost every step of Qwen3 is a matmul: the current data `[M, K]` times a weight matrix `[K, N]`. Here M is how many tokens (pieces of text, chapter 11) are processed at once: the whole prompt when reading it, or just 1 when generating. The blueprint's section 6 lists every weight matrix, like "Gate projection 1024 → 3072", which means K = 1024 numbers go in and N = 3072 come out.

## Review questions

- What's the shape of C if A is `[32, 1024]` and B is `[1024, 3072]`? How many FLOPs?
- Why is the 0.6B-parameter model about 1.2 GB in fp16?
