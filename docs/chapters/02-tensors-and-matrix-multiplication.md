# Chapter 2: Tensors and matrix multiplication

*You need: chapter 1. Blueprint: sections 2, 6 and 9.*

Chapter 1 promised that a model is mostly multiply-add. This chapter shows you the shape of that work, and it's school maths: multiplying, adding, and keeping things in tidy tables.

## Numbers in tables

A single number is a **scalar**: `3.5`. A row of them is a **vector**: `[1, 2, 3]` has three elements. A table is a **matrix**, and its **shape** says how big each side is: two rows of three numbers is shape `[2, 3]`. Give a table any number of dimensions and the general word is **tensor**.

Real shapes are large. In Qwen3-0.6B, one weight matrix turns 1,024 numbers into 2,048, so it is a 1,024 × 2,048 table: about two million numbers, for one small step of one layer.

## How a table lives in memory

Memory has no rows. It is one long line of numbered slots, so a matrix is laid out row after row, an arrangement called **row-major**:

![A matrix is stored row by row in one long line of memory](diagrams/02-row-major-memory.drawio.svg)

To find row `r`, column `c` of a `[2, 3]` matrix, go to slot `r × 3 + c`. That `3`, the distance from one row to the next, is the **stride**. Hold on to one consequence, because the whole project leans on it: reading neighbouring slots is fast, and jumping around is slow.

## Matrix multiplication

Multiply A, shape `[M, K]`, by B, shape `[K, N]`, and you get C, shape `[M, N]`. Each entry `C[i][j]` is made the same way: walk along row `i` of A and down column `j` of B, multiply the pairs, add them up.

```text
A = [1 2 3]     B = [1 0]      C[0][0] = 1·1 + 2·2 + 3·0 = 5
    [4 5 6]         [2 1]      C[0][1] = 1·0 + 2·1 + 3·1 = 5
                    [0 1]      C[1][0] = 4·1 + 5·2 + 6·0 = 14
                               C[1][1] = 4·0 + 5·1 + 6·1 = 11
```

Every output costs K multiply-adds, and there are M × N outputs. So one **matmul**, as everyone calls it, is **M × N × K multiply-adds**.

![Matmul: each output is one row of A times one column of B, added up](diagrams/02-matmul.drawio.svg)

## Counting the work

A **FLOP** is one floating-point operation, one multiply or one add, so a multiply-add is two. A matmul therefore costs **2 × M × N × K FLOPs**; for M = N = K = 1024, about 2.1 billion.

Speed is FLOPs per second, usually in **GFLOPS**, billions per second. If that matmul finishes in 2 ms, you achieved about 1,070 GFLOPS. That's how you'll grade every matmul you write.

## The special case of one row

When M = 1, A is a single row and the matmul becomes a vector times a matrix, known as **GEMV** (general matrix-vector multiply). It happens every time the model produces one new word. It looks like a small matmul, but chapter 6 will show it behaves like a different creature entirely, because each weight is used exactly once.

![GEMV: when M = 1, the matmul becomes a vector times a matrix](diagrams/02-gemv.drawio.svg)

## How big is a number

Every number takes some bytes, and its format is its **dtype** (data type):

| dtype | bytes | what it's like |
| --- | --- | --- |
| fp32 | 4 | an ordinary number with a decimal point, about 7 significant digits |
| fp16 | 2 | half the size, about 3 digits, and nothing above 65,504 |
| bf16 | 2 | the same size as fp16 with fewer digits, but fp32's huge range |
| int8 | 1 | whole numbers from −128 to 127 |

![One number, four sizes: each box is one byte](diagrams/02-dtypes.drawio.svg)

Smaller formats mean fewer bytes to store and move, paid for in accuracy. Chapter 9 is about striking that bargain well.

## Where this shows up

Almost every step of Qwen3 is a matmul: the current data, `[M, K]`, times a weight matrix, `[K, N]`. M is how many **tokens** (pieces of text, met properly in chapter 11) are processed at once: the whole prompt while reading it, or just 1 while writing the reply. When the blueprint lists "Gate projection 1024 → 3072", it means K = 1,024 numbers go in and N = 3,072 come out.

## Before you go on

- What's the shape of C if A is `[32, 1024]` and B is `[1024, 3072]`? How many FLOPs does it take?
- Why is the 0.6-billion-weight model about 1.2 GB in fp16?
