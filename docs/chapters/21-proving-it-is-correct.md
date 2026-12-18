# Chapter 21: Proving it is correct

**You need:** chapters 4 (checking answers), 8 (test shapes), 15 (golden files), 18 (layer diff).
**Serves blueprint:** section 10 (evaluation), phases 10, 11, 13; used by every phase.

You've been checking answers since chapter 4. This chapter puts all those checks into one ladder, from a single kernel up to "does the model still talk sensibly". The rule behind it: **a speed number only counts if the code that produced it is correct.**

## Six levels of checking

| Level | Question | How |
| --- | --- | --- |
| 1 Kernel | does each kernel match PyTorch fp32? | unit tests, every change |
| 2 Pass | does each compiler pass keep the answer and the expected IR? | golden files, each pass on/off |
| 3 Differential | do TileXe, hand-written OpenCL and PyTorch agree on the same input? | before each benchmark |
| 4 Layer | does every layer's hidden state match Hugging Face? | layer diff (ch. 18) |
| 5 End to end | do logits, top token and greedy text match? | phases 10, 11, 13 |
| 6 Quality | is the model still as good? | perplexity and a prompt set |

![Six levels of checking, from one kernel to the whole model](diagrams/21-six-levels.drawio.svg)

## Tolerance: how close is close enough

GPU and CPU add numbers in different orders, so results differ in the last digits. A **tolerance** is the allowed difference. TileXe's error measure: biggest difference ÷ biggest reference value. Starting targets: matmul and GEMV ≤ 2e-3, norms and softmax ≤ 1e-3, attention ≤ 3e-3, embedding and argmax exact. If you loosen one, write down why.

## Test cases every kernel gets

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

## Quality: does it still talk well?

- **Perplexity:** how surprised the model is by real text (lower is better). Use the same 64 windows of 512 tokens from WikiText-2 for every configuration. Target: int8 within 1% of fp16.
- **Prompt set:** 20 fixed prompts with short checkable answers (facts, arithmetic, a translation, a small code task); compare with Hugging Face.
- **Health:** watch for repetition, and check the stop token appears when it should.

## Can you explain it? (the blueprint's own test)

When you can answer these without notes, you've learned what the project set out to teach:

- Why is single-token decode limited by memory bandwidth, and how does the roofline show it?
- What is a sub-group, what does a sub-group reduction replace, and how does tile size change SLM use?
- What does a tile language hide, and what does it cost when the compiler guesses wrong?
- How does one `tl.dot` become an `mma`, and what replaces it on hardware without matrix units?
- Why does quantizing the LM head matter for the 1.7B model?
- Which change in your matmul ladder gave the biggest gain on your roofline?
