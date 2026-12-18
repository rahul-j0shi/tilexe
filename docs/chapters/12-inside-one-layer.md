# Chapter 12: Inside one layer

**You need:** chapter 11 (layers, residual, KV cache).
**Serves blueprint:** section 3 (one decode step), section 8 (forward pass); concepts for phases 3, 5, 10.

Chapter 11 said each layer does attention and an MLP, with a residual add after each. Here's every piece, in the order the data flows. Each piece becomes a kernel in chapter 13.

## The flow of one layer

![Inside one layer (repeated 28 times)](diagrams/12-one-layer.drawio.svg)

## RMSNorm: keep the numbers in a sensible range

Values can drift bigger or smaller through the layers. **RMSNorm** rescales a vector so its typical size is about 1, then multiplies by learned weights `w`:

```text
RMSNorm(x) = x / sqrt(mean(x²) + eps) × w
```

`eps` is a tiny number that avoids dividing by zero. It's a **reduction** (the mean) followed by an elementwise step.

## Attention: Q, K, V

Three matmuls turn each token's hidden state into:

- **Q (query):** "what am I looking for?"
- **K (key):** "what do I contain?"
- **V (value):** "what will I hand over if picked?"

For the current token: compare its Q with every past token's K (a dot product each), giving one score per past token. Turn scores into weights that add up to 1 (softmax, below). Take the weighted average of the past tokens' V vectors. That's attention.

**Causal:** a token may only look at itself and earlier tokens, never later ones. A **causal mask** blocks the rest.

**Scale:** scores are divided by `sqrt(128)` before softmax, to keep them from getting too large.

![Attention for the newest token: compare, weigh, mix](diagrams/12-attention.drawio.svg)

## Heads and GQA

Attention runs as several independent **heads**, each working on a 128-number slice. Qwen3 has **16 query heads** but only **8 K/V heads**: each K/V head is shared by 2 query heads. This is **grouped-query attention (GQA)**. It halves the KV cache.

![Grouped-query attention: 16 query heads share 8 K/V heads](diagrams/12-gqa.drawio.svg)

## Softmax: scores to weights

```text
softmax(x)_i = exp(x_i − max) / sum of exp(x_j − max)
```

Subtracting the maximum first stops `exp` from overflowing. The **online** version finds the max and the sum in one pass: keep a running max `m` and running sum `s`; when a bigger value arrives, shrink `s` by `exp(old m − new m)` before adding.

## QK-norm (Qwen3's extra)

Qwen3 applies RMSNorm to **each 128-wide head** of Q and K, right after projecting. Same maths as RMSNorm, on smaller pieces.

## RoPE: telling attention where each token is

Attention by itself doesn't know token order. **RoPE** (rotary position encoding) rotates pairs of numbers in Q and K by an angle that depends on the token's position. Picture each pair as an arrow on a clock face, turned a little more for each later position. When Q and K are compared, the angle between them encodes how far apart the tokens are. The base frequency, `rope_theta`, comes from the model's config.

![RoPE: each pair of numbers is turned like a clock hand, more for later positions](diagrams/12-rope.drawio.svg)

## The MLP and SwiGLU

Two matmuls from the same input: **gate** and **up** (2,048 → 6,144 in the 1.7B model). Then:

```text
SwiGLU = SiLU(gate) × up,    SiLU(x) = x × sigmoid(x)
```

SiLU is a smooth on/off switch, so the gate decides how much of each "up" value passes. Then **down** (6,144 → 2,048) brings it back to size.

## Residual adds

After attention and after the MLP, the result is added to the input. This keeps information from earlier layers flowing through. It's kept in **fp32** (chapter 9) because it can grow large.

## Check yourself

- Why does GQA make the KV cache smaller?
- Which pieces here are matmuls, which are reductions, and which are elementwise?
