# Chapter 12: The Qwen3 decoder layer

*You need: chapter 11. Blueprint: sections 3 and 8; ideas for phases 3, 5 and 9.*

One layer, repeated 28 times, is the whole model. Here is every piece in the order data flows through it. Each piece becomes a kernel in chapter 13.

![The Qwen3 decoder layer (repeated 28 times)](diagrams/12-one-layer.drawio.svg)

## The matrices

Every projection is a matmul `[M, K] × [K, N]`: K numbers in, N out.

| Projection | Qwen3-0.6B | Qwen3-1.7B |
| --- | --- | --- |
| Q | 1,024 → 2,048 | 2,048 → 2,048 |
| K, V (each) | 1,024 → 1,024 | 2,048 → 1,024 |
| Output | 2,048 → 1,024 | 2,048 → 2,048 |
| Gate, up (each) | 1,024 → 3,072 | 2,048 → 6,144 |
| Down | 3,072 → 1,024 | 6,144 → 2,048 |

Q is wider than K and V because there are 16 query heads but only 8 key/value heads, each 128 numbers wide (explained below).

## RMSNorm: keeping values in scale

As data passes through layers, its values drift larger or smaller. **RMSNorm** rescales a vector so its typical size is about 1, then multiplies by learned weights `w`:

```text
RMSNorm(x) = x / sqrt(mean(x²) + eps) × w
```

`eps` is a tiny number that prevents division by zero. It's a reduction (the mean) followed by an **elementwise** step, one that treats each number on its own.

## Attention: looking back

Three matmuls turn each token's hidden state into three vectors:

- **Q** (query): what am I looking for?
- **K** (key): what do I contain?
- **V** (value): what will I hand over if chosen?

For the newest token, compare its Q with every earlier token's K by a **dot product**: multiply matching pairs and add them up, exactly like one entry of a matmul, giving one score per earlier token. Turn the scores into weights that add up to 1 (softmax, below). Blend the earlier tokens' V vectors by those weights. That blend is attention.

Two details. Attention is **causal**: a token may look only at itself and earlier tokens, and a **causal mask** blocks the rest. And scores are divided by `sqrt(128)` before softmax, to keep them from growing too large.

![Attention for the newest token: compare, weigh, mix](diagrams/12-attention.drawio.svg)

## Heads, and sharing them

Attention runs as several independent **heads**, each on its own 128-number slice. Qwen3 has **16 query heads** but only **8 key/value heads**, each shared by two query heads. This is **grouped-query attention (GQA)**, and it halves the KV cache.

![Grouped-query attention: 16 query heads share 8 K/V heads](diagrams/12-gqa.drawio.svg)

## Softmax: scores into weights

```text
softmax(x)_i = exp(x_i − max) / sum of exp(x_j − max)
```

`exp(x)` is e (about 2.718) raised to the power x. It makes every score positive and makes big scores much bigger. Subtracting the maximum first keeps `exp` from overflowing.

The **online** version finds the maximum and the sum in a single pass, which matters when a row arrives a tile at a time. Keep a running max `m` and running sum `s`; when a bigger value arrives, shrink `s` by `exp(old m − new m)` before adding. For the scores 1, 3, 2:

| Read | Running max `m` | Running sum `s` |
| --- | --- | --- |
| 1 | 1 | exp(0) = 1 |
| 3 | 3 | 1 × exp(1 − 3) + exp(0) = 1.135 |
| 2 | 3 | 1.135 + exp(2 − 3) = 1.503 |

So softmax(3) = exp(3 − 3) ÷ 1.503 = 0.67, exactly what the two-pass formula gives.

## QK-norm

Qwen3 applies RMSNorm to **each 128-wide head** of Q and K, right after projecting them. Same maths, smaller pieces.

## RoPE: giving attention a sense of order

Attention alone doesn't know which token came first. **RoPE** (rotary position embedding) rotates pairs of numbers in Q and K by an angle that grows with the token's position. Picture each pair as a clock hand turned a little further for each later position. When Q meets K, the angle between them tells how far apart the two tokens are. The base turning speed, `rope_theta`, comes from the model's config.

![RoPE: each pair of numbers is turned like a clock hand, more for later positions](diagrams/12-rope.drawio.svg)

## The MLP and SwiGLU

Two matmuls read the same input: **gate** and **up** (1,024 → 3,072 in the 0.6B model). Then:

```text
SwiGLU = SiLU(gate) × up,    SiLU(x) = x × sigmoid(x)
```

`sigmoid(x)` squeezes any number into the range 0 to 1, so SiLU acts as a smooth valve: the gate decides how much of each "up" value flows through. Then **down** (3,072 → 1,024) brings the vector back to size.

![The MLP with SwiGLU (sizes for Qwen3-0.6B)](diagrams/12-mlp-swiglu.drawio.svg)

## The residual add

After attention, and again after the MLP, the result is added to the layer's input. This keeps earlier information flowing through all 28 layers. The running total is kept in **fp32** (chapter 9) because it can grow large.

## Before you go on

- Why does GQA make the KV cache smaller?
- Which pieces here are matmuls, which are reductions, and which are elementwise?
