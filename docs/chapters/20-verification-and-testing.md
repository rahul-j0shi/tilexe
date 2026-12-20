# Chapter 20: Verification and testing

*You need: chapters 4, 8, 15 and 17. Blueprint: section 10; used by every phase.*

You've been checking answers since chapter 4. This chapter gathers every check into one ladder, from a single kernel to "does the model still talk sense?", under one rule: **a speed number counts only if the code behind it is correct.**

## Six levels of checking

| Level | Question | How, and when |
| --- | --- | --- |
| 1 Kernel | does each kernel match PyTorch fp32? | unit tests, on every change |
| 2 Pass | does each compiler pass keep the answer and the expected IR? | golden files, each pass on and off |
| 3 Differential | do the `tilexe`, `opencl` and `torch` backends agree, operation by operation? | from phase 12, before each benchmark |
| 4 Layer | does every layer's hidden state match Hugging Face? | the layer diff (chapter 17) |
| 5 End to end | do the logits, top token and greedy text match? | phases 9, 10 and 12 |
| 6 Quality | is the model still as good? | perplexity and a prompt set |

![Six levels of checking, from one kernel to the whole model](diagrams/20-six-levels.drawio.svg)

## How different is too different

The GPU and the CPU add numbers in different orders, so their results differ in the last digits. The tolerance sets how much is allowed. TileXe measures error as the biggest difference divided by the biggest reference value. Starting limits: matmul and GEMV 2e-3; norms and softmax 1e-3; attention 3e-3; embedding lookup and choosing the top token, exact. If you loosen one, write down why.

## Cases every kernel must pass

- Aligned, non-aligned and size-1 shapes, and K smaller than the tile.
- Large values (±1,000) for softmax and RMSNorm; rows that are all equal; rows that are all zero.
- Attention at context lengths 1, 2, 127, 128, 129 and 2,048: just below, at and just above a tile edge.
- 200 random shapes per kernel from a fixed seed; a failure prints the seed so you can replay it.
- No `inf` or `NaN` (not-a-number) in any output unless the input had one.

## Checking the whole model

| Check | fp16 | int8 |
| --- | --- | --- |
| Cosine similarity, every layer | ≥ 0.9999 | ≥ 0.999 |
| Same top next token | 100% | ≥ 98% |
| KL divergence of next-token probabilities | ≤ 0.005 | ≤ 0.02 |
| First 32 greedy tokens | identical | report where they first differ |

**KL divergence** measures how different two lists of probabilities are; 0 means identical.

## Is it still a good model

- **Perplexity** measures how surprised the model is by real text; lower is better. Use the same 64 windows of 512 tokens from WikiText-2, a standard collection of Wikipedia articles, for every configuration. Target: int8 within 1% of fp16.
- **A prompt set:** 20 fixed prompts with short, checkable answers (facts, arithmetic, a translation, a small code task), compared with Hugging Face.
- **Health:** watch for repetition, and check the reply ends when it should.

## Before you go on

- Why must every speed number come from code that has just passed its check?
- Why compare int8 and fp16 with perplexity, not just layer-by-layer similarity?
