# Chapter 20: Verification and testing

**Prerequisites:** chapters 4 (checking answers), 8 (test shapes), 15 (golden files), 17 (layer diff).
**Blueprint coverage:** section 10 (evaluation), phases 9, 10, 12; used by every phase.

You've been checking answers since chapter 4. This chapter puts all those checks into one ladder, from a single kernel up to "does the model still talk sensibly". The rule behind it: **a speed number only counts if the code that produced it is correct.**

## Verification levels

| Level | Question | How |
| --- | --- | --- |
| 1 Kernel | does each kernel match PyTorch fp32? | unit tests, every change |
| 2 Pass | does each compiler pass keep the answer and the expected IR? | golden files, each pass on/off |
| 3 Differential | do the `tilexe`, `opencl` and `torch` backends agree on the same input, operation by operation? | phase 12, then before each benchmark |
| 4 Layer | does every layer's hidden state match Hugging Face? | layer diff (ch. 17) |
| 5 End to end | do logits, top token and greedy text match? | phases 9, 10, 12 |
| 6 Quality | is the model still as good? | perplexity and a prompt set |

![Six levels of checking, from one kernel to the whole model](diagrams/20-six-levels.drawio.svg)

## Numerical tolerances

GPU and CPU add numbers in different orders, so results differ in the last digits. A **tolerance** is the allowed difference. TileXe's error measure: biggest difference ÷ biggest reference value. Starting targets: matmul and GEMV ≤ 2e-3, norms and softmax ≤ 1e-3, attention ≤ 3e-3, embedding and argmax exact. If you loosen one, write down why.

## Required kernel test cases

- Aligned, non-aligned and size-1 shapes; K smaller than the tile.
- Large values (±1,000) for softmax and RMSNorm; all-equal rows; all-zero rows.
- Attention at context lengths 1, 2, 127, 128, 129 and 2,048 (just below, at and above a tile edge).
- 200 random seeded shapes per kernel; a failure prints the seed so you can replay it.
- No `inf` or `NaN` ever appears unless the input had one.

## Model-level checks

| Check | fp16 | int8 |
| --- | --- | --- |
| Cosine similarity, every layer | ≥ 0.9999 | ≥ 0.999 |
| Same top-1 next token | 100% | ≥ 98% |
| KL divergence of next-token probabilities | ≤ 0.005 | ≤ 0.02 |
| First 32 greedy tokens | identical | report where they first differ |

**KL divergence** measures how different two probability lists are: 0 means identical.

## Output quality

- **Perplexity:** how surprised the model is by real text (lower is better). Use the same 64 windows of 512 tokens from WikiText-2 (a standard set of Wikipedia articles used for exactly this test) for every configuration. Target: int8 within 1% of fp16.
- **Prompt set:** 20 fixed prompts with short checkable answers (facts, arithmetic, a translation, a small code task); compare with Hugging Face.
- **Health:** watch for repetition, and check the stop token appears when it should.

## Review questions

- Why must every speed number come from code that just passed its correctness check?
- Why compare int8 and fp16 with perplexity, not only with layer-by-layer cosine similarity?
