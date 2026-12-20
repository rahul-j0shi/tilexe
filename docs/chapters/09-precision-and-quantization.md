# Chapter 9: Numeric precision and quantization

*You need: chapters 2, 5 and 6. Blueprint: sections 3 and 8; ideas for phases 4 (v5–v7) and 8.*

Chapter 5 showed that writing speed is bandwidth ÷ bytes of weights. The most direct way to go faster is to **make the weights smaller**. This chapter is how, and what it costs.

## Digits and range

- **fp32** keeps about 7 significant digits.
- **fp16** keeps about 3, and anything above 65,504 becomes infinity, an **overflow**.
- **bf16** keeps only 2–3 digits but reaches as far as fp32.

Qwen3 is published in bf16. Converting to fp16 is safe for almost every number, but a very large one can overflow, so check each tensor's largest value as you convert.

## Store small, add big

Add thousands of small fp16 products into an fp16 total and the total starts losing digits as it grows. TileXe's answer, everywhere:

> **Store** numbers in fp16 (half the bytes to move), but keep the running total in **fp32**.

The total lives in a register, so its extra size costs no bandwidth at all.

## Quantization

**Quantization** stores each weight as a small whole number plus a shared **scale**. TileXe uses **int8, symmetric, in groups of 128**. Symmetric means zero stays zero and the integers run evenly from −127 to 127, so one scale per group is all you need:

1. Take 128 neighbouring weights, a **group**.
2. Divide the largest absolute value by 127. That's the scale `s`.
3. Store each weight as `q = round(w / s)`, a whole number from −127 to 127.
4. To use it, **dequantize**: `w ≈ q × s`.

![int8 quantization of one group (real groups have 128 weights)](diagrams/09-quantize-a-group.drawio.svg)

Each restored weight is within `s / 2` of the original. Smaller groups fit their scales more tightly and lose less, but store more scales.

## Only the weights

TileXe quantizes the **weights**, not the **activations** (the numbers flowing through the model as it runs). A kernel reads int8 weights, multiplies by the scale in registers (**dequantizing on load**), and does fp16 maths. Memory traffic halves; accuracy barely moves.

![Weight-only quantization inside a kernel](diagrams/09-weight-only-path.drawio.svg)

Quantizing activations too would let int8 × int8 products use DP4A when reading prompts. That's a stretch goal, and so is **int4**, two weights per byte: faster again, less accurate, judged by the quality tests in chapter 20.

## What stays precise

| Part | Kept as | Why |
| --- | --- | --- |
| most weights | int8 + fp16 scales | they dominate memory traffic |
| normalization weights | fp32 | tiny, and sensitive to rounding |
| the running hidden state | fp32 | fp16 can overflow here |
| the final scores | fp32 | choosing the next token needs accuracy |

Chapters 11 and 12 introduce each of these parts.

## Before you go on

- Quantize the group `[0.12, -0.4, 0.04]`: what's the scale, what are the stored integers, and how far is each restored weight from the original?
- Why does keeping the total in fp32 cost no extra bandwidth?
