# Chapter 9: Numeric precision and quantization

**Prerequisites:** chapters 2 (dtypes), 5 (bandwidth ceiling), 6 (intensity).
**Blueprint coverage:** section 3 (fp16 storage, fp32 accumulation), section 8 (execution dtypes, quantization); concepts for phases 4 (v5–v7), 9.

Chapter 5 showed generation speed ≈ bandwidth ÷ bytes of weights. So the most direct way to go faster is: **make the weights smaller**. This chapter is how, and what it costs.

## Precision and range

- **fp32** keeps ~7 significant digits.
- **fp16** keeps ~3. And anything above 65,504 becomes infinity (an **overflow**).
- **bf16** keeps ~2–3 digits, but can hold numbers as big as fp32 can.

Qwen3 ships in bf16. Converting bf16 → fp16 is safe for most numbers but can overflow for very large ones, so check each tensor's largest value when converting.

## Low-precision storage, high-precision accumulation

Adding thousands of small fp16 products into an fp16 total loses digits as the total grows. The fix TileXe uses everywhere:

> **Store** numbers in fp16 (half the bytes to move), but keep the running total in **fp32** (accurate).

Multiplying in fp16 and accumulating in fp32 costs nothing in bandwidth, because the total lives in a register.

## Integer quantization

**Quantization** means storing each weight as a small integer plus a shared **scale**. TileXe uses **int8, symmetric, per group of 128**. "Symmetric" means zero stays zero and the integers run evenly from −127 to 127, so one scale per group is all you store:

1. Take 128 neighbouring weights (a **group**).
2. Find the biggest absolute value, divide by 127: that's the scale `s`.
3. Store each weight as `q = round(w / s)`, a whole number from −127 to 127.
4. To use it: `w ≈ q × s`.

Tiny example with a group of three:

![int8 quantization of one group (real groups have 128 weights)](diagrams/09-quantize-a-group.drawio.svg)

Here it's exact; in general each restored weight is within `s / 2` of the original. Smaller groups give smaller scales and less error, but more scales to store.

## Weight-only quantization

TileXe quantizes only the **weights**, not the data flowing through the model (the **activations**). The kernel reads int8 weights, multiplies by the scale **in registers** (called **dequantizing on load**), and does fp16 maths. Memory traffic halves; maths stays accurate.

Quantizing activations too (int8 × int8) would let you use DP4A (chapter 3) for speed when reading prompts. That's a stretch goal.

![Weight-only quantization inside a kernel](diagrams/09-weight-only-path.drawio.svg)

## Tensors kept at higher precision

| Part | Kept as | Why |
| --- | --- | --- |
| Most weights | int8 + fp16 scales | they dominate memory traffic |
| Norm weights | fp32 | tiny, and sensitive to rounding |
| Running hidden state (residual) | fp32 | fp16 can overflow here |
| Final scores (logits) | fp32 | choosing the next word needs accuracy |

You'll meet "norm", "residual" and "logits" in chapters 11–12.

**int4** (two weights per byte) is a stretch goal: faster again, more error, judged by quality tests (chapter 21).

## Review questions

- Quantize the group `[0.2, -0.4, 0.04]`: what's the scale and what are the stored integers?
- Why does keeping the total in fp32 cost no extra bandwidth?
