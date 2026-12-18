# Chapter 18: The forward pass, running Qwen3 correctly

**You need:** chapters 12 (the layer), 13 (the kernels), 17 (the `.tilexe` file).
**Serves blueprint:** section 8 (forward pass, KV cache, prefill, decode), section 10 (layer-level checks), phase 10.

One full run of the model from tokens to logits is a **forward pass**. You know every piece. The hard part is getting the **whole chain** to match the real model exactly, because one small mistake (a wrong RoPE detail, a mixed-up head) quietly ruins everything after it.

## The strategy: change one thing at a time

1. **Write it in plain PyTorch first**, using your dequantized weights. Compare with Hugging Face's own implementation. This settles the tricky details (RoPE, QK-norm, how 16 query heads share 8 KV heads) before any GPU code is involved.
2. **Record the reference.** Run Hugging Face on five fixed prompts and capture every layer's hidden state with **forward hooks** (small callbacks that save a layer's output as it runs).
3. **Swap in your kernels one operation at a time.** After each swap, run the **layer diff**: compare every layer's hidden state with the reference.
4. **Grow slowly:** 0.6B with one layer → all 28 layers → 1.7B.

If a diff gets worse after a swap, you know exactly which kernel caused it.

![Getting the forward pass right: change one thing, then compare](diagrams/18-swap-one-at-a-time.drawio.svg)

## How to compare: two numbers

- **Max absolute error:** the biggest single difference.
- **Cosine similarity:** whether two vectors point the same way, from −1 to 1. Targets: ≥ 0.9999 in fp16 mode, ≥ 0.999 with int8 weights.

## Two code paths

- **Prefill:** the prompt in chunks of 128 or 512 tokens, using matmul and prefill attention. Only the last position's logits are needed.
- **Decode:** one token per step, using GEMV and decode attention. At most one wait per token, to read back the logits for sampling.

## The KV cache layout

`[layer][kv_head][position][128]` in fp16, allocated once for 2,048 positions. Laid out this way, decode attention reads one head's history as one contiguous run of memory (chapter 5: neighbouring reads are cheap).

![KV cache layout (layer)(kv_head)(position)(128), fp16, 2,048 positions](diagrams/18-kv-cache-layout.drawio.svg)

## Build: phase 10

PyTorch reference → hooks → swap kernels one by one with the layer diff → 0.6B one layer, all layers, then 1.7B. Separate prefill and decode paths. KV cache as above.

**Done when (phase 10 gate):** logits match, and greedy output matches Hugging Face for 32 tokens.
**Gate G6:** if hidden states don't match, fix correctness first. No speed numbers until this passes.

## Check yourself

- Why write a plain PyTorch version before using GPU kernels?
- Why swap kernels one at a time instead of all at once?
